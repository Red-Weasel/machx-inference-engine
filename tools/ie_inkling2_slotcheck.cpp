// Inkling 2 batch slots: run fixed token streams through them every way the server does (prompt parts of many lengths, one-token
// steps, interleaved slots, rewinds). OUT.fp: section and a 128-bit fingerprint (two 64-bit hashes) of every logits read
// (a batched step is one); OUT.f32: every 50th in full. Two builds' files are compared byte for byte.
//   ie-inkling2-slotcheck MODEL_DIR IDS_FILE(int32) OUT
// Uses only API that predates the shared conv rings. One card only: select it with ZE_AFFINITY_MASK.
#include "ie/inkling2.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: %s MODEL_DIR IDS_FILE OUT\n", argv[0]); return 2; }
    std::ifstream f(argv[2], std::ios::binary);
    const std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
    const int32_t* ip = reinterpret_cast<const int32_t*>(raw.data());
    const std::vector<int32_t> ids(ip, ip + raw.size() / 4);
    if (ids.size() < 12000) { std::fprintf(stderr, "need at least 12000 ids, got %zu\n", ids.size()); return 2; }
    std::ofstream out(std::string(argv[3]) + ".f32", std::ios::binary), fpo(std::string(argv[3]) + ".fp", std::ios::binary);
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::info::device::name>().find("Arc") == std::string::npos) { std::fprintf(stderr, "not an Arc GPU\n"); return 1; }
    ie::Inkling2Model m;
    auto must = [](const std::string& e) { if (!e.empty()) { std::fprintf(stderr, "FAILED: %s\n", e.c_str()); std::exit(1); } };
    must(m.load(argv[1], q));
    const double base = m.device_bytes() / 1048576.0;
    // Quick differential: deliberately take the last slot beyond the other two slots' capacity.
    const bool quick = std::getenv("IE_INKLING2_SLOTCHECK_QUICK") != nullptr;
    if (quick) must(m.batch_begin(3, 512, 128, 2048)); else must(m.batch_begin(3, 8192, 256));
    std::printf("model %.0f MiB, with %s %.0f MiB\n", base, quick ? "2 x 512 + main 2048, chunk 128" : "3 slots x 8192", m.device_bytes() / 1048576.0);

    ie::Inkling2RunOptions ro;
    ro.record_routes = false;
    size_t rows = 0, checks = 0;
    auto put = [&](const float* p, size_t n) {
        uint64_t h[3] = {checks, 0xcbf29ce484222325ull, 0x9E3779B97F4A7C15ull};
        for (size_t i = 0; i < n; ++i) {
            uint32_t u; std::memcpy(&u, p + i, 4);
            h[1] = (h[1] ^ u) * 0x100000001b3ull;
            h[2] = (h[2] + u) * 0xff51afd7ed558ccdull; h[2] ^= h[2] >> 32;
        }
        fpo.write(reinterpret_cast<const char*>(h), sizeof h);
        if (rows % 50 == 0) out.write(reinterpret_cast<const char*>(p), std::streamsize(n * 4));
        ++rows;
    };
    auto fwd = [&](uint32_t s, size_t at, size_t n) {                   // n ids from `at` in one call (it splits into chunks of 256)
        ie::Inkling2Result r;
        must(m.batch_forward(s, std::vector<int32_t>(ids.begin() + at, ids.begin() + at + n), ro, r));
        put(r.last_logits.data(), r.last_logits.size());
    };
    auto step = [&](const std::vector<uint32_t>& sl, size_t at) {
        std::vector<int32_t> t;
        for (size_t i = 0; i < sl.size(); ++i) t.push_back(ids[at + 7 * i]);
        std::vector<float> lg;
        must(m.batch_step(sl, t, lg));
        put(lg.data(), lg.size());
    };
    auto section = [&](const char* name) { std::printf("%-28s rows so far %zu\n", name, rows); std::fflush(stdout); ++checks; };

    if (quick) {
        fwd(2, 30, 775); fwd(0, 0, 130); fwd(1, 800, 255); step({2,0,1}, 3000);
        // 776 -> 704 is beyond the per-slot 32-row rewind and restores a mark; then branch.
        must(m.batch_truncate(2, 704)); step({2}, 4000); fwd(2, 5000, 79);
        must(m.batch_truncate(0, 129)); step({0,2}, 3300); fwd(1, 1800, 125);
        for (size_t i=0;i<36;++i) step({1,2,0}, 6000+i);
        must(m.batch_truncate(1, m.batch_pos(1)-32)); fwd(1, 2300, 33);
        must(m.batch_truncate(0, 0)); fwd(0, 29, 259); step({2,0,1}, 9000);
        section("mixed main, marks, branch"); out.close(); fpo.close();
        if (!out || !fpo) return 1;
        std::printf("DONE %zu sections, %zu rows\n",checks,rows); return 0;
    }

    // 1. prompt lengths around every ring size, then steps, then short parts, then steps
    for (size_t n : {1, 2, 3, 4, 5, 31, 32, 33, 34, 35, 36, 37, 70, 255, 256, 257, 258, 259, 260, 300, 515, 1500, 3000}) {
        must(m.batch_truncate(1, 0));
        fwd(1, 11, n);
        for (size_t k = 0; k < 5; ++k) step({1}, 4000 + k);
        for (size_t p : {1, 2, 3, 5, 34, 36, 300}) { fwd(1, 4100 + p, p); step({1}, 4500 + p); }
        for (size_t k = 0; k < 40; ++k) step({1}, 4600 + k);            // wraps the slots' rings
        fwd(1, 4700, 90);
    }
    section("prompt lengths");

    // 2. three conversations interleaved as the server does: one reads its prompt in parts while the others answer
    for (uint32_t s = 0; s < 3; ++s) must(m.batch_truncate(s, 0));
    fwd(0, 0, 700);
    for (size_t part = 0; part < 6; ++part) { fwd(1, 1000 + 256 * part, part == 5 ? 77 : 256); step({0}, 5000 + part); }
    for (size_t part = 0; part < 4; ++part) { fwd(2, 3000 + 256 * part, part == 3 ? 2 : 256); step({0, 1}, 5100 + part); }
    for (size_t k = 0; k < 50; ++k) step({0, 1, 2}, 5200 + k);
    for (size_t k = 0; k < 5; ++k) step({2, 0}, 5300 + k);
    fwd(0, 5400, 33);
    step({0, 1, 2}, 5500);
    section("interleaved slots");

    // 3. rewinds inside the new reach (32), right after a prompt and after answering, then each kind of continuation
    for (size_t back : {1, 2, 3, 4, 17, 29, 31, 32})
        for (size_t steps : {0, 1, 45})
            for (size_t cont : {1, 3, 20, 300}) {
                must(m.batch_truncate(1, 0));
                fwd(1, 200, 600);
                for (size_t k = 0; k < steps; ++k) step({1}, 5600 + k);
                must(m.batch_truncate(1, uint32_t(m.batch_pos(1) - back)));
                if (cont == 1) step({1}, 5700); else fwd(1, 5700, cont);
                for (size_t k = 0; k < 4; ++k) step({1}, 6100 + k);
            }
    section("rewinds");

    // 4. long rewinds to the multiples of 32 (the marks) mixed with everything else, two conversations, a fixed random sequence.
    // Every position rewound to is one any build reaching 256 back accepts; hw / cw / lo follow the model's own bookkeeping.
    {
        struct St { uint32_t npos = 0, hw = 0, cw = 0, lo = 0; } st[2];
        uint64_t rng = 88172645463325252ull;
        auto rnd = [&](uint32_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return uint32_t(rng % n); };
        size_t marks = 0, shorts = 0, steps = 0, parts = 0, again = 0;
        const uint32_t lens[] = {1, 2, 3, 29, 31, 32, 33, 64, 100, 255, 256, 257, 300, 700};
        bool after[2] = {false, false};                                 // the last operation was a rewind
        for (uint32_t s = 0; s < 2; ++s) must(m.batch_truncate(s, 0));
        auto moved = [&](uint32_t s, uint32_t n) { auto& t = st[s]; t.npos += n; t.hw = std::max(t.hw, t.npos); t.cw = std::max(t.cw, t.npos); after[s] = false; };
        for (uint32_t op = 0; op < 900; ++op) {
            const uint32_t s = rnd(2), kind = rnd(10);
            auto& t = st[s];
            if (std::max(st[0].npos, st[1].npos) > 7000) { for (uint32_t i = 0; i < 2; ++i) { must(m.batch_truncate(i, 0)); st[i] = {}; after[i] = false; } }
            if (t.npos < 40 || kind < 3) { const uint32_t n = lens[rnd(14)]; fwd(s, rnd(11000), n); moved(s, n); ++parts; }
            else if (kind < 6) {
                const uint32_t n = 1 + rnd(60);
                const bool both = rnd(2) && st[1 - s].npos >= 40;
                for (uint32_t k = 0; k < n; ++k) { if (both) step({0, 1}, rnd(11000)); else step({s}, rnd(11000)); }
                moved(s, n); if (both) moved(1 - s, n);
                ++steps;
            } else {
                const uint32_t low = std::max({t.hw > 256 ? t.hw - 256 : 1u, t.cw > 32 ? t.cw - 32 : 1u, t.lo, 1u});
                uint32_t to = 0;
                if (kind < 9) {                                         // a mark, anywhere in the reach
                    const uint32_t c0 = std::max(1u, t.hw > 256 ? (t.hw - 256 + 31) / 32 : 1u), c1 = t.npos / 32;
                    if (c0 <= c1) { to = 32 * (c0 + rnd(c1 - c0 + 1)); if (to < low) ++marks; }
                } else if (low <= t.npos) { to = low + rnd(t.npos - low + 1); ++shorts; }
                if (!to) continue;
                must(m.batch_truncate(s, to));
                if (m.batch_pos(s) != to) must("batch_pos after a rewind");
                if (after[s]) ++again;
                if (to < low) t.cw = t.lo = to;
                t.npos = to;
                after[s] = true;
                if (rnd(2)) { step({s}, rnd(11000)); moved(s, 1); }      // read the 3 rows before the rewind's position at once
            }
        }
        std::printf("random sequence: %zu long rewinds to a mark, %zu short ones, %zu right after another, %zu prompt parts, %zu step runs\n",
                    marks, shorts, again, parts, steps);
        if (marks < 50 || shorts < 20 || again < 10) must("the random sequence covered too little");
    }
    section("random with long rewinds");

    // 5. what is refused (printed, not written: the reach differs between builds on purpose)
    for (uint32_t back : {32u, 33u, 248u, 256u, 257u, 280u}) {           // 600 - 248 = 352 and 600 - 280 = 320 are multiples of 32
        must(m.batch_truncate(2, 0));
        fwd(2, 0, 600);
        const std::string e = m.batch_truncate(2, 600 - back);
        std::printf("rewind %3u of 600 (earliest %u): %s\n", back, m.batch_earliest_restorable(2), e.empty() ? "accepted" : "refused");
    }
    section("refusals");

    // 6. prompt speed (the third run on; not written)
    std::vector<double> ms;
    for (int k = 0; k < 9; ++k) {
        must(m.batch_truncate(0, 0));
        q.wait();
        ie::Inkling2Result r;
        const auto t0 = std::chrono::steady_clock::now();
        must(m.batch_forward(0, std::vector<int32_t>(ids.begin(), ids.begin() + 4096), ro, r));
        q.wait();
        if (k >= 2) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("4096-token prompt, 7 runs: median %.1f ms (%.1f to %.1f), %.0f tok/s\n", ms[3], ms.front(), ms.back(), 4096e3 / ms[3]);
    out.close(); fpo.close();
    if (!out || !fpo) { std::fprintf(stderr, "FAILED: writing %s\n", argv[3]); return 1; }
    std::printf("DONE %zu sections, %zu rows\n", checks, rows);
    return 0;
}
