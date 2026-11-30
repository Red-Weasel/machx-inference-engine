// Qwen27 TP2 hot resident projection chains, using the same XMX op as the opt-in runtime.
#include "ie/gemv_q8_exact_xmx.hpp"
#include "ie/gemv_q8_soa_v2.hpp"
#include "ie/prefill_gemm.hpp"
#include "ie/quant_blocks.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <string_view>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned MaxT = 16;
using Block = ie::block_q8_1x;
using Half = sycl::half;
using Clock = std::chrono::steady_clock;
template<class U> U* alloc(sycl::queue& q, size_t n) {
    auto* p = sycl::malloc_device<U>(n, q);
    if (!p) throw std::bad_alloc();
    return p;
}

bool check(sycl::queue& q, const char* name, unsigned T, unsigned N, Half* y,
           const std::vector<uint16_t>& ref, bool exact) {
    std::vector<uint16_t> out(T * N);
    q.memcpy(out.data(), y, out.size() * 2).wait_and_throw();
    size_t elements = 0, bytes = 0, nonfinite = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const unsigned diff = out[i] ^ ref[i];
        if (diff && !elements) std::printf("T=%u %s first row=%zu col=%zu got=%04x ref=%04x\n",
            T, name, i / N, i % N, unsigned(out[i]), unsigned(ref[i]));
        elements += diff != 0;
        bytes += ((diff & 255) != 0) + ((diff >> 8) != 0);
        nonfinite += (out[i] & 0x7c00) == 0x7c00;
    }
    std::printf("T=%u %-18s different_fp16=%zu/%zu different_bytes=%zu/%zu nonfinite=%zu\n",
        T, name, elements, out.size(), bytes, out.size() * 2, nonfinite);
    return !nonfinite && (!exact || !bytes);
}

enum class Mode { original, hot12, stream12, paired12 };
bool shape(sycl::queue& q, ie::Q27ProjectionShape sh, Mode mode) {
    const unsigned K = sh.k, N = sh.n, NB = K / 32;
    std::printf("\n%s K=%u N=%u\n", sh.name, K, N);
    std::mt19937 rng(20027);
    std::vector<int8_t> hw(N * K);
    std::vector<uint16_t> hd(N * NB);
    std::vector<Half> ha(MaxT * K);
    for (auto& v : hw) v = int(rng() % 255) - 127;
    for (auto& v : hd) v = sycl::bit_cast<uint16_t>(Half((1 + rng() % 997) / 65536.f));
    for (unsigned t = 0; t < MaxT; ++t) {
        for (unsigned k = 0; k < K; ++k) ha[t*K+k] = Half((int(rng()%8191)-4095) / 4096.f);
        ha[t*K] = Half((int(t)-8) / 8.f); // distinct even independently of PRNG
    }
    const size_t plane_bytes = hw.size() + hd.size()*sizeof(uint16_t);
    // Same number of calls/sweep in both R12 arms. Round the budget DOWN.
    const size_t sweep = mode == Mode::original ? 1 : (256ull << 20) / plane_bytes;
    const bool paired_ab = mode == Mode::paired12;
    const bool stream = mode == Mode::stream12 || paired_ab;
    const size_t planes = stream ? sweep : 1;
    if (sweep < 1 || (stream && planes < 2)) throw std::runtime_error("plane budget too small");
    std::printf("weight_planes=%zu weight_MiB=%.1f projections/sweep=%zu\n", planes,
                double(planes * plane_bytes) / (1<<20), sweep);
    auto* ws = alloc<int8_t>(q, planes * hw.size());
    auto* ds = alloc<uint16_t>(q, planes * hd.size());
    auto* dt = alloc<Half>(q, hd.size()); auto* a = alloc<Half>(q, ha.size());
    auto* x = alloc<Block>(q, MaxT * NB); auto* solo = alloc<Block>(q, NB);
    std::vector<uint16_t> ref(MaxT * N);
    const size_t y_size = ref.size() + (paired_ab ? N : 0); // guard even at T=16
    auto* y = alloc<Half>(q, y_size);
    // Identical values at distinct addresses: same arithmetic and solo reference
    // on every plane. Copies/setup never run in a warmup or measured sweep.
    for (size_t i = 0; i < planes; ++i) {
        q.memcpy(ws + i*hw.size(), hw.data(), hw.size());
        q.memcpy(ds + i*hd.size(), hd.data(), hd.size()*2);
    }
    q.memcpy(a, ha.data(), ha.size()*sizeof(Half)); q.memset(y, 0xff, ref.size()*2);
    for (unsigned t = 0; t < MaxT; ++t) {
        ie::quantize_q8_1(q, a + t*K, solo, K);
        ie::gemv_q8_0_soa_q8_sel(q, solo, ws, ds, y + t*N, K, N);
    }
    q.memcpy(ref.data(), y, ref.size()*2).wait_and_throw();
    for (auto bits : ref) if ((bits & 0x7c00) == 0x7c00) throw std::runtime_error("nonfinite/unwritten solo reference");
    bool ok = true;
    enum Chain { dp4a, dnn, xmx, paired };
    const char* names[] = {"quant+dp4a", "scales+oneDNN", "quant+xmx", "quant+xmx-paired"};
    using Events = std::array<sycl::event, 2>;
    auto submit = [&](Chain c, unsigned t, size_t plane, Events* events = nullptr) {
        auto* w = ws + plane*hw.size();
        auto* d = ds + plane*hd.size();
        if (c == dnn) {
            ie::q8_scales_kb_major(q, d, dt, N, NB);
            sycl::event e;
            return ie::gemm_nt_s8_f16_onednn(q, a, w, dt, y, t, N, K, 32, &e);
        }
        auto producer = ie::quantize_q8_1(q, a, x, t*K);
        auto consumer = c == paired ? ie::gemv_q8_exact_xmx_paired(q, x, w, d, y, K, N, t)
                              : c == xmx ? ie::gemv_q8_exact_xmx(q, x, w, d, y, K, N, t)
                                 : ie::gemv_q8_0_soa_q8_batched_sel(q, x, w, d, y, K, N, t);
        if (events) *events = {producer, consumer};
        return true;
    };
    struct Case { Chain c; unsigned t; std::array<double, 11> us; };
    std::vector<Case> cases;
    for (unsigned t = 6; t <= 16; ++t) {
        if (paired_ab ? t < 9 : (mode != Mode::original && t != 12)) continue;
        const bool timed = paired_ab ? t == 12 : (t == 6 || t == 8 || t == 12 || t == 16);
        for (Chain c : {dp4a, dnn, xmx, paired}) {
            // Compare against the deployed opt-in leaf without adding a third timed chain.
            // Only the focused paired regression runs both XMX implementations together.
            if (paired_ab) {
                if (c != xmx && c != paired) continue;
            } else if (c == xmx || c == paired) {
                if ((c == paired) != ie::q27_xmx_paired_shape(K, N, t)) continue;
            }
            if (c == dnn && (mode != Mode::original || !timed || !ie::onednn_available())) continue;
            q.memset(y, 0xff, (paired_ab ? y_size : size_t(t)*N)*2);
            if (!submit(c, t, 0)) {
                std::printf("T=%u oneDNN SKIP (%s)\n", t, ie::onednn_nt_s8_f16_impl(q,t,N,K,32).c_str());
                continue;
            }
            ok &= check(q, names[c], t, N, y, ref, c != dnn);
            if (paired_ab) {
                std::vector<uint16_t> guard(y_size - t*N);
                q.memcpy(guard.data(), y + t*N, guard.size()*2).wait_and_throw();
                if (!std::all_of(guard.begin(), guard.end(), [](uint16_t u) { return u == 0xffff; }))
                    throw std::runtime_error("tail output overwritten");
            }
            for (size_t plane = 1; timed && plane < planes; ++plane) {
                q.memset(y, 0xff, t*N*2);
                if (!submit(c, t, plane)) throw std::runtime_error("rotation submit failed");
                ok &= check(q, names[c], t, N, y, ref, true);
            }
            if (timed) cases.push_back({c, t, {}});
        }
    }
    if (paired_ab && !ok) throw std::runtime_error("paired A/B byte check failed; skipping timing");
    // All primitives already JITted. Sustain load for a full second per shape,
    // then interleave widths AND chains each round (not all T16 at the end).
    std::mt19937 schedule(2048);
    std::shuffle(cases.begin(), cases.end(), schedule);
    auto launch = [&](const Case& c) {
        for (size_t i = 0; i < sweep; ++i)
            if (!submit(c.c, c.t, i % planes)) throw std::runtime_error("previously available chain failed");
        q.wait_and_throw();
    };
    const auto start = Clock::now();
    unsigned warm = 0;
    do {
        for (const Case& c : cases) launch(c);
        ++warm;
    } while (Clock::now()-start < std::chrono::seconds(1) && warm < 4096);
    std::printf("warmup=%u complete sweeps (%.3f s)\n", warm, std::chrono::duration<double>(Clock::now()-start).count());
    for (size_t i = 0; i < cases.front().us.size(); ++i) {
        std::shuffle(cases.begin(), cases.end(), schedule);
        for (Case& c : cases) {
            const auto before = Clock::now();
            launch(c);
            c.us[i] = std::chrono::duration<double,std::micro>(Clock::now()-before).count() / sweep;
        }
    }
    std::sort(cases.begin(), cases.end(), [](const Case& a, const Case& b) {
        return a.t != b.t ? a.t < b.t : a.c < b.c;
    });
    for (Case& c : cases) {
        std::sort(c.us.begin(), c.us.end());
        std::printf("K=%u N=%u T=%u %-18s median_us=%.2f range=[%.2f,%.2f]\n", K,N,c.t,names[c.c],c.us[5],c.us.front(),c.us.back());
        if (mode != Mode::original) {
            // Separate post-timing sweep: sustained logical weight bytes / wall
            // time, plus device-only durations (not a DRAM traffic counter).
            std::vector<Events> events(sweep);
            for (size_t i = 0; i < sweep; ++i) submit(c.c, c.t, i % planes, &events[i]);
            q.wait_and_throw();
            double us[2] = {};
            for (const auto& pair : events) for (int j = 0; j < 2; ++j) {
                using namespace sycl::info::event_profiling;
                us[j] += (pair[j].get_profiling_info<command_end>() - pair[j].get_profiling_info<command_start>()) * 1e-3;
            }
            std::printf("  logical_weight_GB/s=%.1f profile_mean_us quant=%.2f projection=%.2f\n",
                        plane_bytes / (1000.0*c.us[5]), us[0]/sweep, us[1]/sweep);
        }
    }
    sycl::free(y,q); sycl::free(solo,q); sycl::free(x,q); sycl::free(a,q);
    sycl::free(dt,q); sycl::free(ds,q); sycl::free(ws,q);
    return ok;
}
} // namespace

int main(int argc, char** argv) try {
    Mode mode = Mode::original;
    if (argc == 2 && std::string_view(argv[1]) == "--stream-r12") mode = Mode::stream12;
    else if (argc == 2 && std::string_view(argv[1]) == "--hot-r12") mode = Mode::hot12;
    else if (argc == 2 && std::string_view(argv[1]) == "--paired-r12") mode = Mode::paired12;
    else if (argc != 1) { std::fprintf(stderr, "usage: %s [--stream-r12|--hot-r12|--paired-r12]\n", argv[0]); return 2; }
    auto props = mode == Mode::original ? sycl::property_list{sycl::property::queue::in_order{}} :
        sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
    sycl::queue q{sycl::gpu_selector_v, props};
    std::printf("mode=%s\n", argc == 1 ? "all-widths" : argv[1]);
    std::printf("%s | TP2 wall time, runs=11 | single_nd=%d batched_v2=%d oneDNN=%d\n",
        q.get_device().get_info<sycl::info::device::name>().c_str(), ie::gemv_q8_soa_nd_on(),
        ie::gemv_q8_soa_batched_v2_on(), ie::onednn_available());
    bool ok = true;
    for (auto sh : ie::q27_xmx_shapes) {
        if (mode == Mode::paired12 && !ie::q27_xmx_paired_shape(sh.k, sh.n, 12)) continue;
        ok &= shape(q, sh, mode);
    }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "projection experiment failed: %s\n", e.what()); return 2;
}
