// src/model/deepseek41_experts.cpp — see the header.
#include "ie/deepseek41_experts.hpp"
#include "ie/deepseek41_cards.hpp"
#include "ie/cpu_moe_mxfp4.hpp"

#include <cmath>
#include <sched.h>
#include "ie/deepseek41_upload.hpp"
#include "ie/deepseek4_ops.hpp"
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"
#include "ie/hugetlb_pool.hpp"   // 2026-11-05: the staging WARNING names the pool's holders

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <chrono>
#include <string_view>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

namespace ie {

namespace {
inline uint64_t align64(uint64_t x) { return (x + 63) & ~uint64_t(63); }
// Readers in flight over the staging slots: NVMe queue depth for the mmap tier and the load.
constexpr uint32_t kReaders = 8;

constexpr uint64_t kPage = 4096;
// The system's huge page (Hugepagesize in /proc/meminfo; 2 MiB when unreadable): the mmap tier's staging slots are
// MAP_HUGETLB pages (2026-10-27), each slot rounded up to it.
size_t ds41_hugepage_bytes() {
    static const size_t v = [] {
        size_t kb = 0;
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "Hugepagesize: %zu kB", &kb) == 1) break;
            std::fclose(f);
        }
        return kb ? kb << 10 : size_t(2) << 20;
    }();
    return v;
}
// 2026-10-20: IE_DS41_DISK_CACHE -- the disk tier's reads through the page cache instead of O_DIRECT. Unset: a
// tensor-parallel part's row slices through the cache (measured 16.6 -> 17.3 tok/s, the fill 17.0 -> 14.0 ms/step), the
// layer split's expert file O_DIRECT (through the cache it read in half the time and the fill did not shorten:
// 14.0 / 13.4 tok/s, srv/runs/u1-u3). 1: both through the cache; 0: neither.
int ds41_disk_cache() { static const int v = [] { const char* e = std::getenv("IE_DS41_DISK_CACHE"); return e && *e ? (*e == '1' ? 1 : 0) : -1; }(); return v; }
// Read file bytes [off, off+len) into `buf`: O_DIRECT through `dfd` when it exists (the aligned
// superset lands in buf, and *at says where the wanted bytes start), buffered `fd` otherwise
// (*at = 0). O_DIRECT reads may come back short only at end of file, so the loop stops once
// the wanted bytes are in.
std::string read_range(int fd, int dfd, void* buf, uint64_t off, uint64_t len, uint64_t* at) {
    uint8_t* d = static_cast<uint8_t*>(buf);
    uint64_t rd_off = off, want = len; *at = 0;
    if (dfd >= 0) {
        const uint64_t aoff = off & ~(kPage - 1), aend = (off + len + kPage - 1) & ~(kPage - 1);
        rd_off = aoff; want = aend - aoff; *at = off - aoff; fd = dfd;
    }
    const uint64_t need = *at + len;                       // bytes that must be present
    uint64_t got = 0;
    while (got < want) {
        const ssize_t r = ::pread(fd, d + got, size_t(want - got), off_t(rd_off + got));
        if (r < 0) { if (errno == EINTR) continue; return std::string("pread: ") + std::strerror(errno); }
        if (r == 0) { if (got >= need) break; return "pread: unexpected end of file"; }
        got += uint64_t(r);
    }
    return {};
}
// the Phase 4 shuffle, src -> dst over whole planes: engine_byte[j] = nib(v[j/2], j&1) | nib(v[j/2+8], j&1) << 4
inline void permute_plane_ref(const uint8_t* src, uint8_t* qs, uint64_t len0) {   // the scalar reference
    for (uint64_t blk = 0; blk < len0 / 16; ++blk) {
        const uint8_t* v = src + blk * 16; uint8_t* o = qs + blk * 16;
        for (int j = 0; j < 16; ++j) {
            const int sh = (j & 1) * 4;
            o[j] = uint8_t(((v[j >> 1] >> sh) & 0xF) | (((v[(j >> 1) + 8] >> sh) & 0xF) << 4));
        }
    }
}
// The same shuffle, one 16-byte block per SSE2 vector (Phase 15 C0, docs/deepseek41/40): the even
// outputs are (low nibbles of bytes 0-7) | (low nibbles of bytes 8-15) << 4, the odd outputs the
// high nibbles likewise, interleaved. The scalar loop ran instruction-bound at 3.8 ms per slot on
// one core against memcpy's 0.9 (step 0(d)); ds41_permute_plane_selftest checks this against the
// reference on random planes.
inline void permute_plane(const uint8_t* src, uint8_t* qs, uint64_t len0) {
#if defined(__SSE2__)
    const __m128i m4 = _mm_set1_epi8(0x0F), mh = _mm_set1_epi8(int8_t(0xF0));
    for (uint64_t blk = 0; blk < len0 / 16; ++blk) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + blk * 16));
        const __m128i hi = _mm_srli_si128(v, 8);                                        // bytes 8-15 in the low half
        const __m128i ev = _mm_or_si128(_mm_and_si128(v, m4), _mm_slli_epi16(_mm_and_si128(hi, m4), 4));   // even outputs
        const __m128i od = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(hi, mh));    // odd outputs
        _mm_storeu_si128(reinterpret_cast<__m128i*>(qs + blk * 16), _mm_unpacklo_epi8(ev, od));
    }
#else
    permute_plane_ref(src, qs, len0);
#endif
}
std::string plane_check(const Ds4MatPlanes& m, const Ds41Tensor& t, const char* nm) {
    if (!t.w || !t.s) return std::string(nm) + ": not bound";
    // the checkpoint's whole matrix [src_N, src_K/2]; a tensor-parallel slot holds rows [n0, n0 + N) x columns [k0, k0 + K) of it
    if (t.w->shape != std::vector<int64_t>{m.src_N, m.src_K / 2}) return std::string(nm) + ": plane is not [N, K/2]";
    if (t.w->nbytes != uint64_t(m.src_N) * (m.src_K / 2) || t.s->nbytes != uint64_t(m.src_N) * (m.src_K / 32))
        return std::string(nm) + ": byte count disagrees with the layout";
    if (m.n0 + m.N > m.src_N || m.k0 + m.K > m.src_K || m.k0 % 32 || m.K % 32) return std::string(nm) + ": slice outside the matrix or off its 32-blocks";
    return {};
}
// a column slice (K < src_K): each row's bytes are a run inside the source row, so the plane is gathered row by row
inline bool col_sliced(const Ds4MatPlanes& m) { return m.K != m.src_K; }
// Run `pack(i, thread)` for i in [0, n) on kReaders threads; the first error wins, the rest stop.
std::string parallel_fill(uint32_t n, const std::function<std::string(uint32_t, uint32_t)>& pack) {
    std::string err; std::atomic<bool> failed{false};
    // Said once: this file MUST be compiled with -fopenmp (src/CMakeLists.txt sets it per source);
    // without it every pragma here is ignored and the whole fill runs on one thread -- which is
    // how runs C-F of docs/deepseek41/23 measured a "parallel" pack at one thread's speed.
    static std::atomic<bool> reported{false};
    #pragma omp parallel for schedule(dynamic) num_threads(kReaders)
    for (int64_t i = 0; i < int64_t(n); ++i) {
        if (i == 0 && n >= kReaders && omp_get_num_threads() < int(kReaders) && !reported.exchange(true))
            std::fprintf(stderr, "[ds41 tier] WARNING: parallel_fill got %d thread(s) for %u readers (max %d, level %d) -- compiled without OpenMP?\n",
                         omp_get_num_threads(), kReaders, omp_get_max_threads(), omp_get_level());
        if (failed.load(std::memory_order_relaxed)) continue;
        const std::string e = pack(uint32_t(i), uint32_t(omp_get_thread_num()));
        if (!e.empty()) {
            failed.store(true, std::memory_order_relaxed);
            #pragma omp critical
            { if (err.empty()) err = e; }
        }
    }
    return err;
}

// 2026-10-21: true (and a warning) when the expert file at `path` was packed from other weight files than `store`'s (an
// update written over the shards). Its slots are then not used: the tail takes the pack path from the shards, slower and
// right -- the one-slot byte check cannot see an update that leaves the sampled expert alone. A file written before the
// id existed (0) keeps only that check; an unreadable header or another kind of file is left to the checks that report it.
bool ds41_expert_file_foreign(const std::string& path, const SafetensorsModel& store) {
    Ds41ExpertFileHeader hd{};
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool got = pread(fd, &hd, sizeof hd, 0) == ssize_t(sizeof hd);
    close(fd);
    if (!got || std::memcmp(hd.magic, kDs41ExpertFileMagic, 8) != 0 || !hd.weights_id || hd.weights_id == store.files_id()) return false;
    std::fprintf(stderr, "[ds41 tier] WARNING: expert file %s was written from other weight files (weights id %016llx, these shards %016llx): "
                         "not used, the tail reads the shards; rebuild it with ie-ds41-expert-file (or --verify --rebind if the bytes are the same)\n",
                 path.c_str(), (unsigned long long)hd.weights_id, (unsigned long long)store.files_id());
    return true;
}
}  // namespace

bool ds41_permute_plane_selftest(uint64_t bytes, uint32_t seed) {
    std::vector<uint8_t> src(bytes), a(bytes), b(bytes);
    uint32_t x = seed ? seed : 1u; for (auto& v : src) { x = x * 1664525u + 1013904223u; v = uint8_t(x >> 24); }
    permute_plane_ref(src.data(), a.data(), bytes); permute_plane(src.data(), b.data(), bytes);
    return a == b;
}

std::string ds41_slot_pread_file(int dfd, uint64_t off, void* dst, uint64_t bytes, uint32_t slice, uint32_t n_slices, uint64_t* ns_read) {
    if (dfd < 0) return "expert file: not open";
    if (n_slices == 0 || slice >= n_slices) return "expert file: slice out of range";
    if ((off | bytes | reinterpret_cast<uintptr_t>(dst)) & (kPage - 1)) return "expert file: offset, size or destination not 4 KiB-aligned";
    const uint64_t pages = bytes / kPage, p0 = pages * slice / n_slices, p1 = pages * (slice + 1) / n_slices;
    uint8_t* d = static_cast<uint8_t*>(dst) + p0 * kPage; const uint64_t want = (p1 - p0) * kPage; uint64_t got = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (got < want) {
        const ssize_t r = ::pread(dfd, d + got, size_t(want - got), off_t(off + p0 * kPage + got));
        if (r < 0) { if (errno == EINTR) continue; return std::string("expert file pread: ") + std::strerror(errno); }
        if (r == 0) return "expert file pread: unexpected end of file";
        got += uint64_t(r);
    }
    if (ns_read) *ns_read += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    return {};
}

std::string ds41_slot_layout(uint32_t H, uint32_t EF, Ds4SlotLayout& out) { return ds41_slot_layout_tp(H, EF, 0, 1, out); }

std::string ds41_slot_layout_tp(uint32_t H, uint32_t EF, uint32_t part, uint32_t n_parts, Ds4SlotLayout& out) {
    if (H % 32 || EF % 32) return "ds41_slot_layout: H and EF must be multiples of 32";
    if (n_parts == 0 || part >= n_parts || (EF / 32) % n_parts)
        return "ds41_slot_layout: EF's " + std::to_string(EF / 32) + " blocks of 32 do not split in " + std::to_string(n_parts);
    const uint32_t efc = EF / n_parts, ef0 = part * efc;
    auto mat = [](Ds4MatPlanes& m, uint32_t K, uint32_t N, uint32_t sK, uint32_t sN, uint32_t k0, uint32_t n0, uint64_t& cur) {
        m.dt = DType::kMXFP4; m.K = K; m.N = N; m.src_K = sK; m.src_N = sN; m.k0 = k0; m.n0 = n0;
        m.off0 = cur; m.len0 = uint64_t(N) * (K / 2);  cur = align64(cur + m.len0);   // nibbles
        m.off1 = cur; m.len1 = uint64_t(N) * (K / 32); cur = align64(cur + m.len1);   // E8M0
        m.off2 = 0;   m.len2 = 0;
    };
    uint64_t cur = 0;
    // gate / up [EF, H]: this part's rows (its intermediate units); down [H, EF]: the same units as its columns, so a part's
    // down output is a partial sum over its units and the parts' outputs add up to the whole expert's
    mat(out.gate, H, efc, H, EF, 0, ef0, cur); mat(out.up, H, efc, H, EF, 0, ef0, cur); mat(out.down, efc, H, EF, H, ef0, 0, cur);
    out.bytes = cur;
    return {};
}

std::string ds41_slot_pack(const Ds4SlotLayout& lay, const Ds41Tensor& w1, const Ds41Tensor& w3,
                           const Ds41Tensor& w2, void* dst) {
    auto one = [&](const Ds4MatPlanes& m, const Ds41Tensor& t, const char* nm) -> std::string {
        if (auto e = plane_check(m, t, nm); !e.empty()) return e;
        uint8_t* qs = static_cast<uint8_t*>(dst) + m.off0;
        // rows [n0, n0 + N), columns [k0, k0 + K) of the source (the whole matrix outside tensor parallel, where srow == row
        // and the blocks are the plane's in order, as before)
        const uint64_t srow = m.src_K / 2, row = m.K / 2;
        const uint8_t* src = t.w->data + uint64_t(m.n0) * srow + m.k0 / 2;
        // the Phase 4 shuffle, on the host: engine_byte[j] = nib(v[j/2], j&1) | nib(v[j/2+8], j&1) << 4
        // Parallel over the 16-byte blocks (each writes only its own 16 output bytes). Measured
        // (docs/deepseek41/23): this loop's time is the page-fault read of the mapping under it,
        // not the shuffle -- twenty threads moved it 5%; ds41_slot_pack_pread is the fix.
        const int64_t n_blk = int64_t(m.len0 / 16), bpr = int64_t(row / 16);
        #pragma omp parallel for schedule(static)
        for (int64_t blk = 0; blk < n_blk; ++blk) {
            const uint8_t* v = src + uint64_t(blk / bpr) * srow + uint64_t(blk % bpr) * 16; uint8_t* o = qs + blk * 16;
            for (int j = 0; j < 16; ++j) {
                const int sh = (j & 1) * 4;
                o[j] = uint8_t(((v[j >> 1] >> sh) & 0xF) | (((v[(j >> 1) + 8] >> sh) & 0xF) << 4));
            }
        }
        const uint64_t ssrow = m.src_K / 32, srw = m.K / 32;
        const uint8_t* ss = t.s->data + uint64_t(m.n0) * ssrow + m.k0 / 32;
        if (srw == ssrow) std::memcpy(static_cast<uint8_t*>(dst) + m.off1, ss, m.len1);
        else for (uint32_t r = 0; r < m.N; ++r) std::memcpy(static_cast<uint8_t*>(dst) + m.off1 + uint64_t(r) * srw, ss + uint64_t(r) * ssrow, srw);
        return {};
    };
    if (auto e = one(lay.gate, w1, "w1"); !e.empty()) return e;
    if (auto e = one(lay.up,   w3, "w3"); !e.empty()) return e;
    return one(lay.down, w2, "w2");
}

uint64_t ds41_pack_bounce_bytes(const Ds4SlotLayout& lay) {
    // a column-sliced plane (tensor parallel's down) is read as whole source rows, so its read is the source plane's
    auto rd0 = [](const Ds4MatPlanes& m) { return col_sliced(m) ? uint64_t(m.N) * (m.src_K / 2) : m.len0; };
    auto rd1 = [](const Ds4MatPlanes& m) { return col_sliced(m) ? uint64_t(m.N) * (m.src_K / 32) : m.len1; };
    const uint64_t biggest = std::max({rd0(lay.gate), rd0(lay.up), rd0(lay.down), rd1(lay.gate), rd1(lay.up), rd1(lay.down)});
    return (biggest + 2 * kPage + kPage - 1) & ~(kPage - 1);       // the aligned superset of any one plane
}

std::string ds41_slot_pack_pread(const Ds4SlotLayout& lay, const SafetensorsModel& store,
                                 const Ds41Tensor& w1, const Ds41Tensor& w3, const Ds41Tensor& w2,
                                 void* dst, void* bounce, uint64_t* ns_read, uint64_t* ns_permute,
                                 uint32_t slice, uint32_t n_slices) {
    if (!bounce || (reinterpret_cast<uintptr_t>(bounce) & (kPage - 1))) return "pack_pread: bounce must be page-aligned";
    if (n_slices == 0 || slice >= n_slices) return "pack_pread: slice out of range";
    if (lay.gate.len0 % 16 || lay.up.len0 % 16 || lay.down.len0 % 16) return "pack_pread: a nibble plane is not whole 16-byte blocks (the slices would drop its tail)";   // gate 11 finding 3
    auto* bb = static_cast<uint8_t*>(bounce);
    uint64_t nr = 0, np = 0;
    auto tick = [] { return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); };
    auto one = [&](const Ds4MatPlanes& m, const Ds41Tensor& t, const char* nm) -> std::string {
        if (auto e = plane_check(m, t, nm); !e.empty()) return e;
        int fd = -1, dfd = -1; uint64_t off = 0, at = 0;
        if (!store.locate(t.w->data, fd, dfd, off)) return std::string(nm) + ": nibble plane is not inside a shard mapping";
        uint64_t t0 = tick(), t1 = t0;
        if (col_sliced(m)) {
            // tensor parallel's down: columns [k0, k0 + K) of every row. This slice's rows are read whole (one run of the
            // source) and each row's run is permuted out of the bounce; a run is K / 32 whole blocks of the shuffle.
            // Every part reads the SAME whole rows, so they go through the page cache, not O_DIRECT: the parts' concurrent
            // reads of one expert meet in the cache and the disk serves the rows once, not once per card (2026-10-20:
            // O_DIRECT made the 2-card disk tier read 40% more than the layer split's). IE_DS41_TP_DOWN_DIRECT=1: O_DIRECT.
            static const bool down_direct = [] { const char* v = std::getenv("IE_DS41_TP_DOWN_DIRECT"); return v && *v == '1'; }();
            if (!down_direct) dfd = -1;
            const uint64_t srow = m.src_K / 2, row = m.K / 2, ssrow = m.src_K / 32, srw = m.K / 32;
            const uint64_t r0 = uint64_t(m.N) * slice / n_slices, r1 = uint64_t(m.N) * (slice + 1) / n_slices;
            if (r1 == r0) return {};
            if (auto e = read_range(fd, dfd, bb, off + (m.n0 + r0) * srow, (r1 - r0) * srow, &at); !e.empty()) return std::string(nm) + " nibbles: " + e;
            t1 = tick(); nr += t1 - t0;
            for (uint64_t r = r0; r < r1; ++r) permute_plane(bb + at + (r - r0) * srow + m.k0 / 2, static_cast<uint8_t*>(dst) + m.off0 + r * row, row);
            t0 = tick(); np += t0 - t1;
            if (!store.locate(t.s->data, fd, dfd, off)) return std::string(nm) + ": scale plane is not inside a shard mapping";
            if (!down_direct) dfd = -1;
            if (auto e = read_range(fd, dfd, bb, off + (m.n0 + r0) * ssrow, (r1 - r0) * ssrow, &at); !e.empty()) return std::string(nm) + " scales: " + e;
            t1 = tick(); nr += t1 - t0;
            for (uint64_t r = r0; r < r1; ++r) std::memcpy(static_cast<uint8_t*>(dst) + m.off1 + r * srw, bb + at + (r - r0) * ssrow + m.k0 / 32, srw);
            np += tick() - t1;
            return {};
        }
        // this slice's byte range of each plane: 16-byte blocks of the nibble plane, bytes of the scales; a row slice
        // (tensor parallel's gate / up: rows [n0, n0 + N)) is one run of the source starting at row n0. A tensor-parallel
        // part's rows go through the page cache (a slot read again is a memory copy; IE_DS41_DISK_CACHE=0: O_DIRECT)
        if (m.n0 != 0 || m.N != m.src_N) { if (ds41_disk_cache() != 0) dfd = -1; }
        const uint64_t nb = m.len0 / 16, s0 = (nb * slice / n_slices) * 16, s1 = (nb * (slice + 1) / n_slices) * 16;
        const uint64_t c0 = m.len1 * slice / n_slices, c1 = m.len1 * (slice + 1) / n_slices;
        const uint64_t base0 = uint64_t(m.n0) * (m.src_K / 2), base1 = uint64_t(m.n0) * (m.src_K / 32);
        if (s1 > s0) {
            if (auto e = read_range(fd, dfd, bb, off + base0 + s0, s1 - s0, &at); !e.empty()) return std::string(nm) + " nibbles: " + e;
            t1 = tick(); nr += t1 - t0;
            permute_plane(bb + at, static_cast<uint8_t*>(dst) + m.off0 + s0, s1 - s0);
            t0 = tick(); np += t0 - t1;
        }
        if (c1 > c0) {
            if (!store.locate(t.s->data, fd, dfd, off)) return std::string(nm) + ": scale plane is not inside a shard mapping";
            if (auto e = read_range(fd, dfd, bb, off + base1 + c0, c1 - c0, &at); !e.empty()) return std::string(nm) + " scales: " + e;
            t1 = tick(); nr += t1 - t0;
            std::memcpy(static_cast<uint8_t*>(dst) + m.off1 + c0, bb + at, c1 - c0);
            np += tick() - t1;
        }
        return {};
    };
    struct Done { uint64_t *r, *p, &nr, &np; ~Done() { if (r) *r += nr; if (p) *p += np; } } done{ns_read, ns_permute, nr, np};
    if (auto e = one(lay.gate, w1, "w1"); !e.empty()) return e;
    if (auto e = one(lay.up,   w3, "w3"); !e.empty()) return e;
    return one(lay.down, w2, "w2");
}

// The persistent threads end here too, not only in free_storage(): an owner that never calls free_resident() (a tool
// returning on an error) destroyed the readers' condition variables while the threads still waited on them, and
// pthread_cond_destroy blocked forever (2026-09-18, docs/deepseek41/97). Both stops are no-ops once free_storage ran.
Ds41ExpertTier::~Ds41ExpertTier() {
    if (pick_trace_) { std::fclose(pick_trace_); pick_trace_ = nullptr; }
    xchg_drain();
    if (exchanged_) std::fprintf(stderr, "[ds41 tier] layers [%u, %u): %llu exchanges between the fixed VRAM set and RAM (IE_DS41_EXCHANGE=0 turns it off)\n", L0_, L0_ + nL_, (unsigned long long)exchanged_);
    if (promoted_) std::fprintf(stderr, "[ds41 tier] layers [%u, %u): %llu experts promoted from the NVMe tier into RAM homes (IE_DS41_PROMOTE=0 turns it off)\n", L0_, L0_ + nL_, (unsigned long long)promoted_);
    mm_reader_stop(); cpu_stop();
    // B13 gate finding: cpu_.x was a std::vector (freed with the tier); pinned now, so free it here when free_storage did not
    if (cpu_.x && cpu_.x_ctx) { try { sycl::free(cpu_.x, *cpu_.x_ctx); } catch (const std::exception& e) {
        std::fprintf(stderr, "[ds41 tier] freeing the CPU leg's pinned activations failed: %s\n", e.what()); } }
    cpu_.x = nullptr;
}

void Ds41ExpertTier::free_storage(sycl::queue& q) {
    xchg_drain();
    mm_reader_stop();
    // #54: the DMA queue drained before anything its copies touch is freed -- the staging slots (their source) and the
    // bank (their destination) below. The reader waits its own DMAs, so this is idle unless the reader threw mid-fill.
    // A lost device must not throw out of a teardown (as Ds4ExpertCache::free_storage's drain).
    if (dq_) { try { dq_->wait(); } catch (const std::exception& e) {
        std::fprintf(stderr, "[ds41 tier] DMA queue drain failed on free_storage: %s\n", e.what());
    } }
    cpu_stop(); if (cpu_.h_rows) { sycl::free(cpu_.h_rows, q); cpu_.h_rows = nullptr; }
    if (cpu_.x) { sycl::free(cpu_.x, q); cpu_.x = nullptr; cpu_.x_bytes = 0; cpu_.x_ctx.reset(); }
    if (cpu_.h_rows32) { sycl::free(cpu_.h_rows32, q); cpu_.h_rows32 = nullptr; }
    if (bws_.max_tokens) ds4_expert_batch_ws_free(q, bws_);
    if (row_shift_) { sycl::free(row_shift_, q); row_shift_ = nullptr; }
    for (void** p : {reinterpret_cast<void**>(&h_row_tok_), reinterpret_cast<void**>(&h_tk2p_), reinterpret_cast<void**>(&h_w_pk_), reinterpret_cast<void**>(&h_w_pk2_)}) if (*p) { sycl::free(*p, q); *p = nullptr; }
    for (auto* sp : mm_stage_) if (sp) {
        if (stage_imported_) { if (ze_drv_ && ze_release_) reinterpret_cast<ze_result_t (*)(ze_driver_handle_t, void*)>(ze_release_)(static_cast<ze_driver_handle_t>(ze_drv_), sp); munmap(sp, mm_stage_bytes_ ? mm_stage_bytes_ : size_t(lay_.bytes)); }
        else sycl::free(sp, q);
    }
    mm_stage_.clear(); stage_imported_ = false; stage_hugetlb_ = false; mm_stage_bytes_ = 0; ze_drv_ = nullptr; ze_release_ = nullptr;
    if (mm_file_fd_ >= 0) { close(mm_file_fd_); mm_file_fd_ = -1; } mm_file_off_.clear();
    for (void* b : bounce_) std::free(b);
    bounce_.clear();
    if (mm_dev_) { sycl::free(mm_dev_, q); mm_dev_ = nullptr; mm_dev_cap_ = 0; }
    if (dq_) {
        try { dq_->wait_and_throw(); } catch (const std::exception& e) {
            std::fprintf(stderr, "[ds41 tier] DMA queue final drain failed on free_storage: %s\n", e.what());
        }
        dq_.reset();
    }
    cache_.free_storage(); arena_.free_storage();
    ready_ = false; empty_ = false;
}

Ds41ExpertSource Ds41ExpertSource::from(const DeepSeek41Model& m, uint32_t first_layer) {
    const auto& c = m.config();
    Ds41ExpertSource s;
    s.store = &m.store(); s.H = c.dim; s.EF = c.moe_inter_dim;
    s.n_experts = c.n_routed(first_layer); s.top_k = c.n_activated(first_layer);   // the layer kind's counts (the MTP stages: 128 / 3)
    s.n_text_layers = c.n_layers;
    s.layers.resize(c.n_layers + c.n_mtp_layers);
    for (uint32_t L = 0; L < s.layers.size(); ++L) {
        const auto& Lw = m.layers()[L];
        if (Lw.exp_w1.empty()) continue;
        s.layers[L] = Ds41ExpertLayer{Lw.exp_w1.data(), Lw.exp_w3.data(), Lw.exp_w2.data()};
    }
    // the file holds the text layers' experts; an MTP tier (the drafter's) skips it
    if (const char* f = std::getenv("IE_DS41_EXPERT_FILE"); f && *f && first_layer < c.n_layers) s.expert_file = f;
    return s;
}

std::string Ds41ExpertTier::init(sycl::queue& q, const DeepSeek41Model& m, uint32_t first_layer, uint32_t n_layers,
                                 const std::vector<std::vector<uint32_t>>& ranking,
                                 uint32_t n_static, uint32_t n_pinned, uint32_t stream_slots, uint32_t max_tokens,
                                 uint32_t part, uint32_t n_parts,
                                 uint32_t n_elastic, uint64_t elastic_block_bytes) {
    return init(q, Ds41ExpertSource::from(m, first_layer), first_layer, n_layers, ranking, n_static, n_pinned, stream_slots, max_tokens, part, n_parts, n_elastic, elastic_block_bytes);
}

std::string Ds41ExpertTier::init(sycl::queue& q, const Ds41ExpertSource& s, uint32_t first_layer, uint32_t n_layers,
                                 const std::vector<std::vector<uint32_t>>& ranking,
                                 uint32_t n_static, uint32_t n_pinned, uint32_t stream_slots, uint32_t max_tokens,
                                 uint32_t part, uint32_t n_parts,
                                 uint32_t n_elastic, uint64_t elastic_block_bytes) {
    // The OpenMP block time is 0 on every thread of this tier that forks a team (this one, the
    // mmap reader thread of each moe() call, the CPU worker): libiomp5's default lets a team spin
    // 200 ms after every region, and the reader team's spin on the P-cores displaces the host
    // thread that submits the GPU work -- gate 13 isolated it at ~26 ms/token idle (183-189 -> 159-160)
    // and ~190 ms/token under a 400% CPU load (docs/deepseek41/35 step 3). Numerics-free; on by default.
    kmp_set_blocktime(0);
    src_ = s;
    L0_ = first_layer; nL_ = n_layers; E_ = s.n_experts; TK_ = s.top_k;   // the layer kind's counts (the MTP stages: 128 / 3)
    H_ = s.H; EF_ = s.EF / tp_n_; np_ = n_pinned; share_ = n_parts > 1;   // tensor parallel: this part's intermediate units
    if (!s.store || first_layer + n_layers > s.layers.size()) return "tier: layer range out of the model's layers";
    for (uint32_t l = 0; l < n_layers; ++l)
        if (!s.layers[first_layer + l].exp_w1 || !s.layers[first_layer + l].exp_w3 || !s.layers[first_layer + l].exp_w2)
            return "tier: layer " + std::to_string(first_layer + l) + " has no routed experts";
    if (n_parts == 0 || part > n_parts) return "tier: part " + std::to_string(part) + " of " + std::to_string(n_parts) + " parts";
    // part == n_parts: the empty subset -- no expert of any layer (the expert-parallel control arm)
    if (auto e = ds41_slot_layout_tp(H_, s.EF, tp_part_, tp_n_, lay_); !e.empty()) return e;

    if (part == n_parts) {   // the empty subset: a tier that CONSUMES NO RESOURCES (the control arm of docs/38, gate 14 finding 1)
        tier_.assign(n_layers, std::vector<uint8_t>(E_, 3)); empty_ = true; ready_ = true; return {};
    }
    const std::vector<uint64_t> slot_bytes(n_layers, lay_.bytes);
    // this tier's experts per layer, in ranking order: the whole ranking, or its positions == part (mod n_parts)
    std::vector<std::vector<uint32_t>> sub(n_layers);
    tier_.assign(n_layers, std::vector<uint8_t>(E_, 3));
    std::vector<std::vector<uint32_t>> pinned_ids(n_layers);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const auto& r = ranking.at(L0_ + l);
        if (r.size() != E_) return "tier: ranking for layer " + std::to_string(L0_ + l) + " is not a full permutation";
        for (uint32_t i = part; i < E_; i += n_parts) sub[l].push_back(r[i]);
        if (n_static + n_pinned > sub[l].size()) return "tier: static + pinned exceeds this part's expert count";
        for (uint32_t e : sub[l]) tier_[l][e] = 2;
        for (uint32_t i = 0; i < n_static; ++i) tier_[l][sub[l][i]] = 0;
        for (uint32_t i = n_static; i < n_static + n_pinned; ++i) { tier_[l][sub[l][i]] = 1; pinned_ids[l].push_back(sub[l][i]); }
    }
    // The safetensors reader advises its mappings MADV_RANDOM at open (one 4 KB page per
    // fault). Expert bytes no longer go through the mapping at all -- every fill below reads
    // with pread (ds41_slot_pack_pread) -- but the dense path still does; keep the whole-mapping
    // MADV_NORMAL for it. One call per shard. No WILLNEED.
    if (!s.store->advise(MADV_NORMAL)) return "tier: madvise(MADV_NORMAL) failed on a shard mapping";
    mm_stage_.resize(mm_stage_slots_);
    std::string file_path = s.expert_file;
    // the expert file holds whole slots; a tensor-parallel part reads its slice through the pack path instead (a per-part
    // file is not written yet), so its mmap tier pays the pack's permute on each fill
    if (tp_n_ > 1 && !file_path.empty()) {
        std::fprintf(stderr, "[ds41 tier] tensor parallel part %u of %u: the expert file %s holds whole slots; this part's mmap tier reads its slices from the checkpoint\n",
                     tp_part_, tp_n_, file_path.c_str());
        file_path.clear();
    }
    if (!file_path.empty() && ds41_expert_file_foreign(file_path, *s.store)) file_path.clear();
    // the file holds the text layers' experts; an MTP tier (the drafter's) skips it
    if (!file_path.empty()) {
        // the staging slots as memory imported into the driver (docs/40 step 0(c): O_DIRECT into host USM is refused
        // with EFAULT; imported memory takes it and DMAs). An imported pointer is a userptr mapping the driver does not
        // pin: every page the kernel split, collapsed, compacted or swapped forced a rebind on the card's own migrate
        // queue -- the queue that hung in three of three unrecoverable card-0 wedges under V4.1 (09-22, 10-26, 10-27;
        // docs/research/2026-10-27-card0-kernel-queue-wedge-recurrence.md). Since 2026-10-27 the slots are MAP_HUGETLB
        // pages, which the kernel never moves, lay_.bytes rounded up to the huge page, all slots or none; without a
        // reserved pool (vm.nr_hugepages) the anonymous MADV_HUGEPAGE slots of before are kept and a WARNING says so.
        // IE_DS41_STAGE_HUGETLB=0 keeps the anonymous slots (the A/B switch).
        ze_driver_handle_t drv = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context().get_platform());
        void* lib = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD); if (!lib) lib = dlopen("libze_loader.so.1", RTLD_NOW);
        auto getext = lib ? reinterpret_cast<ze_result_t (*)(ze_driver_handle_t, const char*, void**)>(dlsym(lib, "zeDriverGetExtensionFunctionAddress")) : nullptr;
        ze_result_t (*imp)(ze_driver_handle_t, void*, size_t) = nullptr; ze_result_t (*rel)(ze_driver_handle_t, void*) = nullptr;
        if (!getext || getext(drv, "zexDriverImportExternalPointer", reinterpret_cast<void**>(&imp)) != ZE_RESULT_SUCCESS || !imp
                    || getext(drv, "zexDriverReleaseImportedPointer", reinterpret_cast<void**>(&rel)) != ZE_RESULT_SUCCESS || !rel)
            return "tier: IE_DS41_EXPERT_FILE needs the driver's import extension (zexDriverImportExternalPointer), which is not available";
        ze_drv_ = drv; ze_release_ = reinterpret_cast<void*>(rel); stage_imported_ = true;
        const size_t huge = ds41_hugepage_bytes();
        const size_t slot_huge = (size_t(lay_.bytes) + huge - 1) / huge * huge;
        const bool want_huge = [] { const char* e = std::getenv("IE_DS41_STAGE_HUGETLB"); return !(e && *e == '0'); }();
        std::vector<void*> maps; maps.reserve(mm_stage_.size());
        int huge_errno = 0;
        if (want_huge) {
            for (size_t i = 0; i < mm_stage_.size(); ++i) {
                void* m = mmap(nullptr, slot_huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
                if (m == MAP_FAILED) { huge_errno = errno; break; }
                maps.push_back(m);
            }
            if (maps.size() != mm_stage_.size()) { for (void* m : maps) munmap(m, slot_huge); maps.clear(); }
        }
        // import every slot; a slot the driver refuses is reported, the maps before it stay in mm_stage_ for free_storage
        auto import_all = [&](std::vector<void*>& ms, size_t bytes) -> ze_result_t {
            for (size_t i = 0; i < ms.size(); ++i) {
                std::memset(ms[i], 0, bytes);   // the pages exist from here (a hugetlb reservation is a promise until the first touch)
                if (const ze_result_t r = imp(drv, ms[i], bytes); r != ZE_RESULT_SUCCESS) {
                    for (size_t j = i; j < ms.size(); ++j) munmap(ms[j], bytes);
                    for (size_t j = 0; j < i; ++j) mm_stage_[j] = static_cast<uint8_t*>(ms[j]);
                    return r;
                }
            }
            for (size_t i = 0; i < ms.size(); ++i) mm_stage_[i] = static_cast<uint8_t*>(ms[i]);
            return ZE_RESULT_SUCCESS;
        };
        stage_hugetlb_ = !maps.empty();
        mm_stage_bytes_ = stage_hugetlb_ ? slot_huge : size_t(lay_.bytes);
        std::string why_not;   // why the slots are not hugetlb pages (empty: they are, or IE_DS41_STAGE_HUGETLB=0)
        if (stage_hugetlb_) {
            if (const ze_result_t r = import_all(maps, slot_huge); r != ZE_RESULT_SUCCESS) {
                // the driver refused hugetlb memory: release what it took, drop the pages, go on with the anonymous slots
                for (uint8_t*& sp : mm_stage_) if (sp) { rel(drv, sp); munmap(sp, slot_huge); sp = nullptr; }
                maps.clear(); stage_hugetlb_ = false; mm_stage_bytes_ = size_t(lay_.bytes);
                why_not = "the driver refused to import hugetlb memory (0x" + std::to_string(unsigned(r)) + ")";
            }
        } else if (want_huge)
            why_not = std::string("MAP_HUGETLB failed (") + std::strerror(huge_errno) + ")";
        if (!stage_hugetlb_) {
            if (!why_not.empty())
                std::fprintf(stderr, "[ds41 tier] WARNING: the staging slots are anonymous (movable) memory: %s. Reserve "
                                     "vm.nr_hugepages >= %zu pages of %zu MiB (this tier's %u slots x %zu; one tier per card), e.g. a line "
                                     "'vm.nr_hugepages = N' in /etc/sysctl.d, so the driver never rebinds a page the kernel moved "
                                     "(docs/research/2026-10-27-card0-kernel-queue-wedge-recurrence.md)\n",
                             why_not.c_str(), (slot_huge / huge) * mm_stage_.size(), huge >> 20, mm_stage_slots_, slot_huge / huge);
            if (!why_not.empty())   // 2026-11-05: the pool and who holds it (a container's PostgreSQL had 141 of the 320 pages for a week)
                std::fprintf(stderr, "[ds41 tier]   %s\n", hugetlb_pool_advice(hugetlb_pool_status(), (slot_huge / huge) * mm_stage_.size()).c_str());
            for (size_t i = 0; i < mm_stage_.size(); ++i) {
                void* m = mmap(nullptr, mm_stage_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (m == MAP_FAILED) { for (void* p : maps) munmap(p, mm_stage_bytes_); return "tier: staging mmap failed"; }
                madvise(m, mm_stage_bytes_, MADV_HUGEPAGE); maps.push_back(m);
            }
            if (const ze_result_t r = import_all(maps, mm_stage_bytes_); r != ZE_RESULT_SUCCESS)
                return "tier: staging import failed (0x" + std::to_string(unsigned(r)) + ")";
        }
    } else
        for (auto& sp : mm_stage_) { sp = sycl::malloc_host<uint8_t>(lay_.bytes, q); if (!sp) return "tier: pinned staging alloc failed"; }
    bounce_.assign(kReaders, nullptr);
    for (auto& b : bounce_)
        if (posix_memalign(&b, size_t(kPage), size_t(ds41_pack_bounce_bytes(lay_))) != 0) return "tier: bounce alloc failed";
    dq_ = std::make_unique<sycl::queue>(q.get_context(), q.get_device(), sycl::property_list{sycl::property::queue::in_order{}});
    const auto& store = *s.store;
    if (tp_n_ > 1) {
        // tensor parallel: the sliced read path (every fill below, in 1 and in 3 reader slices) against the in-memory pack of
        // the same part (ds41_tp_slice_test proves that one against the whole expert), one expert, byte for byte
        void* a = nullptr; void* b = nullptr;
        if (posix_memalign(&a, size_t(kPage), size_t(lay_.bytes)) != 0 || posix_memalign(&b, size_t(kPage), size_t(lay_.bytes)) != 0) { std::free(a); return "tier: tp sample alloc failed"; }
        const auto& Lw = s.layers[L0_]; const uint32_t ex = sub[0].empty() ? 0u : sub[0].back();
        std::memset(a, 0, size_t(lay_.bytes)); std::memset(b, 0xA5, size_t(lay_.bytes));
        std::string e = ds41_slot_pack(lay_, Lw.exp_w1[ex], Lw.exp_w3[ex], Lw.exp_w2[ex], a);
        if (e.empty()) e = ds41_slot_pack_pread(lay_, store, Lw.exp_w1[ex], Lw.exp_w3[ex], Lw.exp_w2[ex], b, bounce_[0]);
        bool same = e.empty() && std::memcmp(a, b, size_t(lay_.bytes)) == 0;
        std::memset(b, 0x5A, size_t(lay_.bytes));
        for (uint32_t sl = 0; same && e.empty() && sl < 3; ++sl) e = ds41_slot_pack_pread(lay_, store, Lw.exp_w1[ex], Lw.exp_w3[ex], Lw.exp_w2[ex], b, bounce_[0], nullptr, nullptr, sl, 3);
        same = same && e.empty() && std::memcmp(a, b, size_t(lay_.bytes)) == 0;
        std::free(a); std::free(b);
        if (!same) return "tier: tensor parallel part " + std::to_string(tp_part_) + " of " + std::to_string(tp_n_) + ": the sliced read of layer " + std::to_string(L0_) +
                          " expert " + std::to_string(ex) + " differs from the pack" + (e.empty() ? std::string() : " (" + e + ")");
    }

    // pinned tier: arena slots, pread-packed straight into the pinned slot, kReaders at a time
    if (n_pinned) {
        if (auto e = arena_.init_set_per_layer(q, slot_bytes, E_, pinned_ids); !e.empty()) return "tier arena: " + e;
        for (uint32_t l = 0; l < n_layers; ++l) {
            const auto& Lw = s.layers[L0_ + l];
            const auto e = parallel_fill(uint32_t(pinned_ids[l].size()), [&](uint32_t i, uint32_t th) -> std::string {
                const uint32_t ex = pinned_ids[l][i];
                void* dst = arena_.slot(l, ex);
                if (!dst) return "tier arena: no slot for pinned expert " + std::to_string(ex);
                if (auto s = ds41_slot_pack_pread(lay_, store, Lw.exp_w1[ex], Lw.exp_w3[ex], Lw.exp_w2[ex], dst, bounce_[th]); !s.empty())
                    return "tier pack (layer " + std::to_string(L0_ + l) + ", expert " + std::to_string(ex) + "): " + s;
                return {};
            });
            if (!e.empty()) return e;
        }
    } else {
        if (auto e = arena_.init_set_per_layer(q, slot_bytes, E_, std::vector<std::vector<uint32_t>>(n_layers)); !e.empty())
            return "tier arena (empty): " + e;
    }
    // VRAM: static + stream slots per layer. Static installs go through the pinned staging
    // slots, a batch of readers at a time, then one DMA each.
    if (auto e = cache_.init(q, arena_, n_static + stream_slots, 0, n_static, 0, n_elastic, elastic_block_bytes); !e.empty()) return "tier cache: " + e;
    // Phase 15 C2: the expert file -- validated, coverage counted, one slot checked byte for byte
    if (!file_path.empty()) {
        const int fd = open(file_path.c_str(), O_RDONLY), dfd = open(file_path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0 || dfd < 0) { const int en = errno; if (fd >= 0) close(fd); if (dfd >= 0) close(dfd); return "tier: IE_DS41_EXPERT_FILE " + file_path + ": " + std::strerror(en); }
        Ds41ExpertFileHeader hd{};
        if (pread(fd, &hd, sizeof hd, 0) != ssize_t(sizeof hd) || std::memcmp(hd.magic, kDs41ExpertFileMagic, 8) != 0) { close(fd); close(dfd); return "tier: expert file: not an IESLOT01 file"; }
        if (hd.H != H_ || hd.EF != EF_ || hd.n_layers != s.n_text_layers || hd.n_experts != E_ || hd.slot_bytes != lay_.bytes) { close(fd); close(dfd);
            return "tier: expert file: layout mismatch (H " + std::to_string(hd.H) + " EF " + std::to_string(hd.EF) + " layers " + std::to_string(hd.n_layers) + " experts " + std::to_string(hd.n_experts) + " slot " + std::to_string(hd.slot_bytes) + ")"; }
        std::vector<uint64_t> table(size_t(hd.n_layers) * hd.n_experts);
        if (pread(fd, table.data(), table.size() * 8, off_t(hd.table_off)) != ssize_t(table.size() * 8)) { close(fd); close(dfd); return "tier: expert file: table read failed"; }
        close(fd);
        mm_file_off_.assign(size_t(n_layers) * E_, 0);
        uint32_t covered = 0, wanted = 0; int32_t sl0 = -1; uint32_t se0 = 0;
        for (uint32_t l = 0; l < n_layers; ++l) for (uint32_t e = 0; e < E_; ++e) if (tier_[l][e] == 2) {
            ++wanted; const uint64_t o = table[size_t(L0_ + l) * E_ + e];
            if (o) { mm_file_off_[size_t(l) * E_ + e] = o; ++covered; if (sl0 < 0) { sl0 = int32_t(l); se0 = e; } }
        }
        if (covered) {   // the sample: the pack path's bytes == the file's, byte for byte
            void* a = nullptr; void* b = nullptr;
            if (posix_memalign(&a, kPage, size_t(lay_.bytes)) != 0 || posix_memalign(&b, kPage, size_t(lay_.bytes)) != 0) { std::free(a); close(dfd); return "tier: expert file: sample alloc failed"; }
            const auto& Lw = s.layers[L0_ + uint32_t(sl0)];
            std::string e1 = ds41_slot_pack_pread(lay_, store, Lw.exp_w1[se0], Lw.exp_w3[se0], Lw.exp_w2[se0], a, bounce_[0]);
            std::string e2 = e1.empty() ? ds41_slot_pread_file(dfd, mm_file_off_[size_t(sl0) * E_ + se0], b, lay_.bytes, 0, 1, nullptr) : std::string();
            const bool same = e1.empty() && e2.empty() && std::memcmp(a, b, size_t(lay_.bytes)) == 0;
            std::free(a); std::free(b);
            // stays fatal (2026-10-21): each card's tier samples its own expert, so skipping here could leave another card
            // whose sample happened to match running the stale file; the weights id above is the same answer on every card
            if (!same) { close(dfd); mm_file_off_.clear(); return "tier: expert file REFUSED: layer " + std::to_string(L0_ + uint32_t(sl0)) + " expert " + std::to_string(se0) + " differs from the pack path" + (e1.empty() ? "" : " (" + e1 + ")") + (e2.empty() ? "" : " (" + e2 + ")") +
                                         " -- rebuild it with ie-ds41-expert-file, or IE_DS41_EXPERT_FILE=0 to load without it"; }
        }
        mm_file_fd_ = dfd;
        // 2026-10-20: IE_DS41_DISK_CACHE=1 reads the file through the page cache instead of O_DIRECT: the RAM the
        // pinned tier leaves free (~35 GB on a 256 GB box) then keeps the disk tier's recently used slots, so a slot read
        // again is a memory copy, not an NVMe read. The same bytes either way; the cache is the kernel's, reclaimable.
        // Off by default: on the 2-card split it halved the reads but not the fill (ds41_disk_cache).
        if (ds41_disk_cache() == 1) {
            const int cfd = open(file_path.c_str(), O_RDONLY);
            if (cfd >= 0) { close(dfd); mm_file_fd_ = cfd; }
        }
        std::fprintf(stderr, "[ds41 tier] expert file %s: covers %u of this tier's %u mmap experts (layers %u..%u); staging imported (%s); %s%s\n",
                     file_path.c_str(), covered, wanted, L0_, L0_ + n_layers - 1,
                     stage_hugetlb_ ? "hugetlb pages, never moved by the kernel"
                     : [] { const char* e = std::getenv("IE_DS41_STAGE_HUGETLB"); return e && *e == '0'; }() ? "anonymous memory, MOVABLE: IE_DS41_STAGE_HUGETLB=0"
                                                                                                             : "anonymous memory, MOVABLE: see the WARNING above",
                     covered ? "one slot verified byte for byte" : "nothing to verify",
                     mm_file_fd_ != dfd ? "; read through the page cache" : "");
    }
    cpu_start(q);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const auto& Lw = s.layers[L0_ + l]; const auto& r = sub[l];
        for (uint32_t b0 = 0; b0 < n_static; b0 += mm_stage_slots_) {
            const uint32_t bn = std::min(mm_stage_slots_, n_static - b0);
            const auto e = parallel_fill(bn, [&](uint32_t i, uint32_t th) -> std::string {
                const uint32_t s = b0 + i;
                if (auto err = ds41_slot_pack_pread(lay_, store, Lw.exp_w1[r[s]], Lw.exp_w3[r[s]], Lw.exp_w2[r[s]], mm_stage_[i], bounce_[th]); !err.empty())
                    return "tier static pack (layer " + std::to_string(L0_ + l) + ", expert " + std::to_string(r[s]) + "): " + err;
                return {};
            });
            if (!e.empty()) return e;
            for (uint32_t i = 0; i < bn; ++i)
                if (auto err = cache_.install_static(l, r[b0 + i], b0 + i, mm_stage_[i]); !err.empty()) return "tier install_static: " + err;
        }
    }
    if (auto e = ds4_expert_batch_ws_alloc(q, max_tokens, TK_, H_, EF_, bws_); !e.empty()) return "tier batch ws: " + e;
    { const size_t n = size_t(max_tokens) * TK_;
      h_row_tok_ = sycl::malloc_host<int32_t>(n, q); h_tk2p_ = sycl::malloc_host<int32_t>(n, q); h_w_pk_ = sycl::malloc_host<float>(n, q); h_w_pk2_ = sycl::malloc_host<float>(n, q);
      if (!h_row_tok_ || !h_tk2p_ || !h_w_pk_ || !h_w_pk2_) return "tier: pinned packing staging alloc failed"; }
    if (src_.f16_rescale) {   // #74: the per-packed-row power of two of the SwiGLU rescale (a clean row keeps 0)
        row_shift_ = sycl::malloc_device<int32_t>(size_t(max_tokens) * TK_, q);
        if (!row_shift_) return "tier: row shift alloc failed";
    }
    ready_ = true;
    return {};
}

void Ds41ExpertTier::cpu_start(sycl::queue& q) {
    const char* on = std::getenv("IE_DS41_CPU_MISS");
    cpu_.on = !(on && *on && std::string(on) == "0");   // ON since gate 20 (docs/52): -7.6 ms/token under EP; =0 the kill switch
    { const char* pv = std::getenv("IE_DS41_PROMOTE"); promote_ = !(pv && *pv == '0') && !share_ && tp_n_ <= 1; }   // default ON (2026-11-11); =0 the fixed RAM tier
    { const char* xv = std::getenv("IE_DS41_EXCHANGE"); exchange_ = (xv && *xv ? *xv == '1' : exchange_default_) && !share_ && tp_n_ <= 1 && !adaptive_; }
    if (exchange_) heat_growth_ = 1.003f;   // (the replay: a longer memory holds the set as well and exchanges far less)
    if (!cpu_.on) return;
    if (share_) cpu_.qstar = 0.60f;                         // under expert parallel (a parity share): the sweep's optimum (docs/52); 0.30 for a whole tier
    if (const char* qs = std::getenv("IE_DS41_QSTAR")) cpu_.qstar = std::max(0.f, std::min(1.f, float(std::atof(qs))));
    if (const char* qs = std::getenv("IE_DS41_QSTAR_MULTI")) cpu_.qstar_multi = std::max(0.f, std::min(1.f, float(std::atof(qs))));
    // 2026-10-21: a chunk above cont_rows skips the leg entirely (tensor parallel's 4096-row forwards included). The env takes
    // up to 4096; the default stays 2048 everywhere: under TP the leg on 4096-row chunks measured 352 / 351 tok/s against
    // 352 / 349 without (a 23,581-token prompt, A-B-A-B; an earlier single pair, 325 -> 357, was noise), and
    // the split's 4096-row forwards lose with the leg too (505 -> 384).
    if (const char* v = std::getenv("IE_DS41_CPU_CONT_ROWS")) cpu_.cont_rows = uint32_t(std::max(0, std::min(4096, std::atoi(v))));
    if (const char* qs = std::getenv("IE_DS41_QSTAR_CONT")) cpu_.qstar_cont = std::max(0.f, std::min(1.f, float(std::atof(qs))));
    const char* ev = std::getenv("IE_DS41_CPU_CORES");
    const std::string cores = !cpu_cores_override_.empty() ? cpu_cores_override_ : ev && *ev ? std::string(ev) : ds41_cpu_leg_default_cores();
    cpu_.cores = ds41_parse_cores(cores);
    if (cpu_.cores.empty()) { cpu_.on = false; std::fprintf(stderr, "[ds41 tier] CPU miss path OFF: no cores for it (\"%s\")\n", cores.c_str()); return; }
    cpu_.nthreads = int(cpu_.cores.size());
    if (cpu_.x) { sycl::free(cpu_.x, q); cpu_.x = nullptr; cpu_.x_bytes = 0; }   // (a second start: no leak)
    cpu_.x = sycl::malloc_host<float>(size_t(cpu_.max_rows()) * H_, q);
    if (cpu_.x) { cpu_.x_bytes = uint64_t(cpu_.max_rows()) * H_ * 4; cpu_.x_ctx = q.get_context(); }
    if (!cpu_.x) { cpu_.on = false; std::fprintf(stderr, "[ds41 tier] CPU miss path OFF: the pinned activation staging (%zu MiB) could not be allocated\n", size_t(cpu_.max_rows()) * H_ * 4 >> 20); return; }
    std::fill_n(cpu_.x, size_t(cpu_.max_rows()) * H_, 0.f);
    cpu_.lay = &lay_; cpu_.scratch.assign(size_t(kCpuExpertRows) * 2 * EF_, 0.f); cpu_.out.assign(size_t(kCpuExpertRows) * H_, 0.f);
    cpu_.fscratch.assign(cpu_experts_fused_scratch(H_, EF_), 0.f);
    cpu_.h_rows = sycl::malloc_host<sycl::half>(size_t(cpu_.max_rows()) * TK_ * H_, q);
    if (cpu_.cont_rows > CpuMiss::kMaxRows || src_.fp32_out)   // fp32_out: decode rows land fp32 too
        cpu_.h_rows32 = sycl::malloc_host<float>(size_t(std::max(cpu_.cont_rows, CpuMiss::kMaxRows)) * TK_ * H_, q);
    if (cpu_.cont_rows > CpuMiss::kMaxRows && !cpu_.h_rows32) cpu_.cont_rows = 0;   // no fp32 staging: continuations keep the GPU route
    cpu_.stop = false; cpu_.pending = false; cpu_.done = true;
    // the reader threads (this thread's OpenMP team) keep off the worker's cores: pinned to the rest
    {
        std::vector<int> rest; const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        for (int c = 0; c < ncpu; ++c) if (std::find(cpu_.cores.begin(), cpu_.cores.end(), c) == cpu_.cores.end()) rest.push_back(c);
        if (!rest.empty()) {
            cpu_set_t set; CPU_ZERO(&set); for (int c : rest) CPU_SET(c, &set);
            sched_setaffinity(0, sizeof set, &set);                          // the host thread
            #pragma omp parallel num_threads(kReaders)
            { sched_setaffinity(0, sizeof set, &set); }                        // its reader team
        }
    }
    cpu_.th = std::thread([this] { cpu_run(); });
    // 2026-10-20: the shares' defaults scaled to this box's link and leg (ds41_qstar_factor; a share an env names stays as named).
    // Not under expert parallel: its 0.60 was swept with half the E-cores per tier, a reference not measured yet.
    if (link_gbs_ > 0 && !share_) {
        const double cpu_gbs = cpu_probe_gbs(), f = ds41_qstar_factor(link_gbs_, cpu_gbs);
        const char* off = std::getenv("IE_DS41_QSTAR_AUTO");
        const bool scale = f != 1.0 && !(off && *off == '0');
        const float q0 = cpu_.qstar, m0 = cpu_.qstar_multi, c0 = cpu_.qstar_cont;
        if (scale) {
            if (!std::getenv("IE_DS41_QSTAR")) cpu_.qstar = ds41_qstar_scale(cpu_.qstar, f);
            if (!std::getenv("IE_DS41_QSTAR_MULTI")) cpu_.qstar_multi = ds41_qstar_scale(cpu_.qstar_multi, f);
            if (!std::getenv("IE_DS41_QSTAR_CONT")) cpu_.qstar_cont = ds41_qstar_scale(cpu_.qstar_cont, f);
        }
        std::fprintf(stderr, "[ds41 tier] this box: link %.1f GB/s, CPU leg %.1f GB/s of expert weights (the shares were swept at %.0f / %.1f): factor %.2f, "
                             "q* %.2f -> %.2f, verify %.2f -> %.2f, continuation %.2f -> %.2f%s\n", link_gbs_, cpu_gbs, kDs41RefLinkGBs, kDs41RefCpuGBs,
                     f, q0, cpu_.qstar, m0, cpu_.qstar_multi, c0, cpu_.qstar_cont,
                     f == 1.0 ? " (within 2x of that box, or a rate unknown: kept)" : scale ? " (IE_DS41_QSTAR_AUTO=0 keeps the defaults)" : " (IE_DS41_QSTAR_AUTO=0: kept)");
    }
    std::fprintf(stderr, "[ds41 tier] CPU miss path ON: q* %.2f (PCIe share of the pinned misses), %d threads on cores %s\n", cpu_.qstar, cpu_.nthreads, cores.c_str());
    if (cpu_.cont_rows > CpuMiss::kMaxRows) std::fprintf(stderr, "[ds41 tier] ... and continuation chunks up to %u rows, split by cost at q* %.2f\n", cpu_.cont_rows, cpu_.qstar_cont);
}

double Ds41ExpertTier::cpu_probe_gbs() {
    // up to 16 pinned experts, one per layer round-robin (~285 MB: DRAM, not cache), one zero row each, through the worker
    // exactly as a decode step's leg; the best of two timed passes after a warm one. The rows land in h_rows before any
    // forward reads it.
    constexpr uint32_t kProbe = 16;
    std::vector<const void*> slots;
    for (uint32_t k = 0; k < E_ && slots.size() < kProbe; ++k) {
        bool any = false;
        for (uint32_t l = 0; l < tier_.size() && slots.size() < kProbe; ++l) {
            uint32_t seen = 0;
            for (uint32_t e = 0; e < E_; ++e)
                if (tier_[l][e] == 1 && seen++ == k) { if (const void* p = arena_.slot(l, e)) { slots.push_back(p); any = true; } break; }
        }
        if (!any) break;
    }
    if (slots.empty() || slots.size() > size_t(cpu_.max_rows()) * TK_) return 0;
    double best_ms = 0;
    for (int pass = 0; pass < 3; ++pass) {
        cpu_.work.clear();
        for (uint32_t i = 0; i < slots.size(); ++i) cpu_.work.push_back({slots[i], i, 0u});
        cpu_.limit = 10.f; cpu_.f32 = false;
        { std::lock_guard<std::mutex> lk(cpu_.mu); cpu_.pending = true; cpu_.done = false;
          cpu_.done_a.store(false, std::memory_order_relaxed); cpu_.pending_a.store(true, std::memory_order_release); }
        cpu_.cv.notify_all();
        { std::unique_lock<std::mutex> lk(cpu_.mu); cpu_.cv.wait(lk, [&] { return cpu_.done; }); }
        if (pass && cpu_.work_ms > 0 && (best_ms == 0 || cpu_.work_ms < best_ms)) best_ms = cpu_.work_ms;
    }
    cpu_.work.clear();
    return best_ms > 0 ? double(slots.size()) * double(lay_.bytes) / (best_ms * 1e6) : 0;
}

void Ds41ExpertTier::mm_reader_post(int which, std::function<void()> job) {
    MmReader& r = mmr_[which];
    if (!r.th.joinable()) {
        r.stop = false; r.pending = false; r.done = true;
        r.th = std::thread([&r] {
            kmp_set_blocktime(0);                                  // once: this thread is the team's master for its whole life
            for (;;) {
                std::unique_lock<std::mutex> lk(r.mu);
                r.cv.wait(lk, [&] { return r.pending || r.stop; });
                if (r.stop) return;
                r.pending = false; auto job = std::move(r.job); lk.unlock();
                job();
                lk.lock(); r.done = true; lk.unlock(); r.cv.notify_all();
            }
        });
    }
    { std::lock_guard<std::mutex> lk(r.mu); r.job = std::move(job); r.pending = true; r.done = false; }
    r.cv.notify_all();
}

void Ds41ExpertTier::mm_reader_wait(int which) {
    MmReader& r = mmr_[which];
    if (!r.th.joinable()) return;
    std::unique_lock<std::mutex> lk(r.mu);
    r.cv.wait(lk, [&] { return r.done; });
}

void Ds41ExpertTier::mm_reader_stop() {
    for (auto& r : mmr_) {
        if (!r.th.joinable()) continue;
        { std::unique_lock<std::mutex> lk(r.mu); r.cv.wait(lk, [&] { return r.done; }); r.stop = true; }
        r.cv.notify_all(); r.th.join();
    }
}

void Ds41ExpertTier::cpu_stop() {
    if (!cpu_.th.joinable()) return;
    { std::lock_guard<std::mutex> lk(cpu_.mu); cpu_.stop = true; }
    cpu_.cv.notify_all(); cpu_.th.join();
}

// The worker: one OpenMP team, every thread pinned to its core once, then requests forever.
namespace {
// B66: the leg's hand-offs (a layer's work to the worker, its end to the host thread) spin up to IE_DS41_CPU_SPIN_US
// (default 2000 us; 0 = none) on the flag before the mutex / cv sleep they always end in -- a futex wake from an idle
// core costs tens of us, twice per layer. Scheduling only: the work and its order are unchanged.
void cpu_spin(const std::atomic<bool>& flag) {
    static const int us = [] { const char* v = std::getenv("IE_DS41_CPU_SPIN_US"); return v ? std::max(0, std::atoi(v)) : 2000; }();
    if (us <= 0 || flag.load(std::memory_order_acquire)) return;
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (!flag.load(std::memory_order_acquire)) {
        for (int i = 0; i < 64; ++i) _mm_pause();
        if (std::chrono::steady_clock::now() >= end) return;
    }
}
}  // namespace

void Ds41ExpertTier::cpu_run() {
    const auto& cores = cpu_.cores;
    // this thread's team too (see init). B66: the team spins 1 ms after a region before it sleeps, so a leg's back-to-back
    // regions (three per expert) find it awake; the team owns its own cores. Scheduling only, bit-identical. MiMo A-B-A,
    // 7 held-out prompts: -11.9 % ms/token. IE_DS41_CPU_BLOCKTIME=N sets N ms; =0 is v0.2.21's sleep-at-once.
    const char* bt = std::getenv("IE_DS41_CPU_BLOCKTIME");
    kmp_set_blocktime(bt ? std::max(0, std::atoi(bt)) : 1);
    #pragma omp parallel num_threads(cpu_.nthreads)
    {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(cores[size_t(omp_get_thread_num()) % cores.size()], &set);
        sched_setaffinity(0, sizeof set, &set);
    }
    for (;;) {
        cpu_spin(cpu_.pending_a);   // B66: a layer's leg usually arrives within the spin; else the cv sleep below
        std::unique_lock<std::mutex> lk(cpu_.mu);
        cpu_.cv.wait(lk, [&] { return cpu_.pending || cpu_.stop; });
        if (cpu_.stop) return;
        cpu_.pending = false; cpu_.pending_a.store(false, std::memory_order_relaxed); lk.unlock();
        const auto tw = std::chrono::steady_clock::now();
        size_t i_row = 0;
        cpu_.runs = 0;
        // B66: the whole list in one team region (cpu_experts_mxfp4_fused): one barrier per expert instead of ~5 regions,
        // the stores done by the thread that computed the entries; bit-identical (cpu_moe_mxfp4_test section 5).
        // IE_DS41_CPU_FUSED=0 keeps the per-expert loop below.
        static const bool fused = [] { const char* v = std::getenv("IE_DS41_CPU_FUSED"); return !(v && *v == '0'); }();
        if (fused) {
            cpu_.jobs.clear();
            for (size_t i = 0; i < cpu_.work.size();) {   // the runs, as the loop below forms them
                size_t j = i + 1;
                while (j < cpu_.work.size() && j - i < kCpuExpertRows && cpu_.work[j].slot == cpu_.work[i].slot) ++j;
                CpuExpertJob jb{}; jb.slot = cpu_.work[i].slot; jb.R = uint32_t(j - i); jb.out_row = uint32_t(i);
                for (uint32_t r = 0; r < jb.R; ++r) jb.xs[r] = cpu_.x + size_t(cpu_.work[i + r].tok) * H_;
                cpu_.jobs.push_back(jb);
                i = j;
            }
            cpu_.runs = uint32_t(cpu_.jobs.size());
            struct Rows { sycl::half* h; float* h32; bool f32; uint32_t H; } rows{cpu_.h_rows, cpu_.h_rows32, cpu_.f32, H_};
            cpu_experts_mxfp4_fused(cpu_.jobs.data(), cpu_.jobs.size(), *cpu_.lay, cpu_.fscratch.data(), cpu_.limit, cpu_.nthreads,
                [](void* c, uint32_t row, uint32_t k0, uint32_t k1, const float* src) {
                    auto& d = *static_cast<Rows*>(c);
                    sycl::half* dst = d.h + size_t(row) * d.H + k0;
                    for (uint32_t k = 0; k < k1 - k0; ++k) dst[k] = sycl::half(src[k]);   // as the GPU stores its own (fp16)
                    if (d.f32) std::copy_n(src, k1 - k0, d.h32 + size_t(row) * d.H + k0);   // and fp32, for the XMX route
                }, &rows);
        } else
        for (size_t i = 0; i < cpu_.work.size();) {
            // the run of rows on one expert (the leg lists an expert's rows together): its weights are read once for the
            // run (cpu_expert_mxfp4_rows, bit-identical per row); a lone row keeps the one-row kernel
            size_t j = i + 1;
            while (j < cpu_.work.size() && j - i < kCpuExpertRows && cpu_.work[j].slot == cpu_.work[i].slot) ++j;
            const uint32_t R = uint32_t(j - i);
            ++cpu_.runs;
            if (R == 1) cpu_expert_mxfp4(cpu_.work[i].slot, *cpu_.lay, cpu_.x + size_t(cpu_.work[i].tok) * H_, cpu_.scratch.data(), cpu_.out.data(), cpu_.limit, cpu_.nthreads);
            else {
                const float* xs[kCpuExpertRows];
                for (uint32_t r = 0; r < R; ++r) xs[r] = cpu_.x + size_t(cpu_.work[i + r].tok) * H_;
                cpu_expert_mxfp4_rows(cpu_.work[i].slot, *cpu_.lay, xs, R, cpu_.scratch.data(), cpu_.out.data(), cpu_.limit, cpu_.nthreads);
            }
            if (cpu_mxfp4_team()) {   // B66: the same stores, the R rows' entries split over the team (each entry its own conversion)
                const size_t n = size_t(R) * H_, base = i_row * H_;
                const float* o = cpu_.out.data();
                #pragma omp parallel for schedule(static) num_threads(cpu_.nthreads)
                for (int64_t k = 0; k < int64_t(n); ++k) {
                    cpu_.h_rows[base + size_t(k)] = sycl::half(o[k]);
                    if (cpu_.f32) cpu_.h_rows32[base + size_t(k)] = o[k];
                }
                i_row += R;
            } else
            for (uint32_t r = 0; r < R; ++r, ++i_row) {
                const float* o = cpu_.out.data() + size_t(r) * H_;
                sycl::half* dst = cpu_.h_rows + i_row * H_; for (uint32_t k = 0; k < H_; ++k) dst[k] = sycl::half(o[k]);   // the row, as the GPU stores its own (fp16)
                if (cpu_.f32) std::copy_n(o, H_, cpu_.h_rows32 + i_row * H_);                                               // and fp32, for the XMX route
            }
            i = j;
        }
        cpu_.work_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
        lk.lock(); cpu_.done = true; cpu_.done_a.store(true, std::memory_order_release); lk.unlock(); cpu_.cv.notify_all();
    }
}

std::string Ds41ExpertTier::prewarm(const std::vector<std::vector<uint32_t>>& ranking) {
    if (!ready_ || empty_) return {};
    const uint32_t S = cache_.stream_slots();
    std::vector<int32_t> ids; std::vector<uint32_t> slots;
    for (uint32_t l = 0; l < nL_; ++l) {
        if (L0_ + l >= ranking.size()) return "tier prewarm: the ranking has no layer " + std::to_string(L0_ + l);
        ids.clear();
        for (uint32_t e : ranking[L0_ + l]) if (ids.size() < S && e < E_ && tier_[l][e] == 1 && arena_.slot(l, e)) ids.push_back(int32_t(e));
        slots.assign(ids.size(), kDs4NoSlot);
        if (!ids.empty()) cache_.acquire(l, ids.data(), uint32_t(ids.size()), slots.data()).wait();
        cache_.acquire(l, nullptr, 0, nullptr);   // nothing reads these slots: drop the in-use marks (a pipelined acquire would keep them a generation)
    }
    cache_.transfer_queue().wait_and_throw();
    return {};
}

void Ds41ExpertTier::stage_x(sycl::queue& q, const float* x, uint32_t T) {
    cpu_.x_staged = nullptr; cpu_.x_staged_rows = 0;
    if (!cpu_.on || !cpu_.x || T == 0 || T > CpuMiss::kMaxRows) return;   // a decode step's rows only
    q.memcpy(cpu_.x, x, size_t(T) * H_ * 4);
    cpu_.x_staged = x; cpu_.x_staged_rows = T;
}

void Ds41ExpertTier::prefetch(uint32_t L, const int32_t* ids, uint32_t n, uint32_t cap) {
    if (!ready_ || empty_ || L < L0_ || L >= L0_ + nL_ || !n || !cap) return;
    const uint32_t l = L - L0_;
    if (pf_pending_.size() != nL_) { pf_pending_.assign(nL_, 0); pf_ev_.assign(nL_, sycl::event{}); }
    if (pf_pending_[l]) return;                       // the last one was never consumed (no moe(L) since): leave it
    int32_t want[16]; uint32_t slots[16]; uint32_t m = 0;
    cap = std::min<uint32_t>({cap, 16u, cache_.stream_slots() / 2});   // never more than half the stream partition on guesses
    for (uint32_t i = 0; i < n && m < cap; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && uint32_t(e) < E_ && tier_[l][e] == 1 && arena_.slot(l, uint32_t(e)) && !cache_.is_resident(l, uint32_t(e))) want[m++] = e;
    }
    if (!m) return;
    std::fill(slots, slots + m, kDs4NoSlot);
    pf_ev_[l] = cache_.acquire(l, want, m, slots);    // H2D on the transfer queue, not waited
    cache_.acquire(l, nullptr, 0, nullptr);           // nothing reads these slots yet: drop the in-use marks (as prewarm does)
    pf_pending_[l] = 1; pf_issued_ += m;
}

std::string Ds41ExpertTier::moe(sycl::queue& q, uint32_t L, const float* x, const int32_t* ridx, const float* rw,
                                uint32_t T, float* y, float swiglu_limit) {
    const bool x_on_host = cpu_.x_staged == x && cpu_.x_staged_rows == T && x;   // stage_x ran for this call (and a wait followed)
    cpu_.x_staged = nullptr; cpu_.x_staged_rows = 0;
    if (!ready_) return "tier: not initialised";
    if (L < L0_ || L >= L0_ + nL_) return "tier: layer " + std::to_string(L) + " is not in this tier";
    if (empty_) { st_ = Ds41TierStats{}; ep_rows_.clear(); if (pre_groups_) pre_groups_(); if (!ep_export_ && y) q.memset(y, 0, size_t(T) * H_ * 4).wait(); return {}; }   // nothing to serve (the caller's pre-groups work still runs: gate 18 finding 3)
    if (T > bws_.max_tokens) return "tier: T exceeds the batch workspace";
    static const bool profile_miss_waits = [] {
        const char* value = std::getenv("IE_DS41_MISS_WAIT_PROFILE");
        return value && std::string_view(value) == "1";
    }();
    const bool profile_wait = profile_miss_waits && T == 1 && tp_n_ <= 1 && !ep_export_ && !ep_import_;
    auto ms_since = [](const std::chrono::steady_clock::time_point& t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
    double upload_wait_ms = 0, cpu_wait_ms = 0, exchange_wait_ms = 0, prefetch_wait_ms = 0;
    auto wait_pending = [profile_wait, &ms_since](sycl::event& event, double& elapsed) {
        if (profile_wait) {
            const auto start = std::chrono::steady_clock::now();
            event.wait();
            elapsed = ms_since(start);
        } else {
            event.wait();
        }
    };
    const auto local_layer = L - L0_;
    if (local_layer < xchg_pending_.size() && xchg_pending_[local_layer]) {
        wait_pending(xchg_ev_[local_layer], exchange_wait_ms);
        xchg_pending_[local_layer] = 0;
    }
    if (local_layer < pf_pending_.size() && pf_pending_[local_layer]) {
        wait_pending(pf_ev_[local_layer], prefetch_wait_ms);
        pf_pending_[local_layer] = 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t fetched0 = cache_.stats().bytes_fetched;   // the pinned tier's H2D bytes, counted at the cache's misses
    const uint64_t shits0 = cache_.stats().stream_hits;       // ... and the pinned experts a stream slot already held
    const uint32_t l = L - L0_, H = H_, EF = EF_, K = TK_, E = E_;
    const auto& Lw = src_.layers[L];
    st_ = Ds41TierStats{};

    // ---- counting sort by expert (V4's packing) -------------------------------------------
    bws_.routes.resize(T);
    for (uint32_t t = 0; t < T; ++t) {
        bws_.routes[t].clear();
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t e = ridx[size_t(t) * K + k];
            if (e < 0 || uint32_t(e) >= E) return "tier: expert id out of range";
            bws_.routes[t].push_back({uint32_t(e), rw[size_t(t) * K + k]});
        }
    }
    build_moe_packing(bws_.routes, E, K, bws_.pk);
    const uint32_t TK = T * K;
    std::copy_n(bws_.pk.sorted_idx.data(), TK, h_row_tok_);     q.memcpy(bws_.row_tok, h_row_tok_, TK * 4);   // pinned sources: the enqueues do not block (Phase 18)
    std::copy_n(bws_.pk.tk_to_packed.data(), TK, h_tk2p_);     q.memcpy(bws_.tk2p, h_tk2p_, TK * 4);
    std::copy_n(bws_.pk.weights_packed.data(), TK, h_w_pk_);   q.memcpy(bws_.w_pk, h_w_pk_, TK * 4);
    ds4_expert_gather_cast(q, x, bws_.row_tok, bws_.xp, TK, H);
    quantize_q8_1(q, bws_.xp, bws_.xp_q8, TK * H);
    if (!ep_export_) q.memset(y, 0, size_t(T) * H * 4);            // export mode has no y: the rows are the product
    const auto& off = bws_.pk.expert_offsets;

    // ---- partition the occupied experts: static/pinned run through the stream-slot groups
    // now; the mmap experts are filled MEANWHILE on a reader thread (DMAs on dq_) and run as
    // one last group once the fill has landed. Before this the fill and the groups ran back to
    // back, 8.4 s + 7.0 s at pp2048 (docs/deepseek41/23, run G).
    std::vector<uint32_t> occ, mm; occ.reserve(E); bool alien = false; ep_rows_.clear();
    for (uint32_t e = 0; e < E; ++e) {
        if (off[e + 1] <= off[e]) continue;
        if (tier_[l][e] == 3) {
            // another tier's expert (expert parallel). With an importer those rows arrive from the
            // other tier before the scatter and keep their real weights (bit-exact with the whole
            // tier); without one they carry weight 0 and a zeroed row, so the scatter adds nothing
            if (!ep_import_) for (uint32_t rrow = off[e]; rrow < off[e + 1]; ++rrow) bws_.pk.weights_packed[rrow] = 0.f;
            q.memset(static_cast<sycl::half*>(bws_.yp) + uint64_t(off[e]) * H, 0, size_t(off[e + 1] - off[e]) * H * 2);
            alien = true; continue;
        }
        if (ep_export_) for (uint32_t rrow = off[e]; rrow < off[e + 1]; ++rrow) ep_rows_.push_back(int32_t(rrow));
        if (tier_[l][e] == 2) mm.push_back(e); else occ.push_back(e);
    }
    if ((adaptive_ || promote_ || exchange_) && T <= CpuMiss::kMaxRows) {   // the experts' recent use (decode steps only: a prefill uses them all)
        if (heat_.empty()) { heat_.assign(size_t(nL_) * E, 0.f); heat_inc_.assign(nL_, 1.f); }
        float* ht = heat_.data() + size_t(l) * E; float& inc = heat_inc_[l];
        inc *= heat_growth_;
        if (inc > 1e18f) { for (uint32_t e = 0; e < E; ++e) ht[e] /= inc; inc = 1.f; }
        for (uint32_t e = 0; e < E; ++e) if (off[e + 1] > off[e]) ht[e] += inc;
    }
    if (T <= 16) {   // IE_DS41_PICK_TRACE: this step's experts, with where each one lives right now
        if (!pick_trace_tried_) {
            pick_trace_tried_ = true;
            if (const char* tp = std::getenv("IE_DS41_PICK_TRACE"); tp && *tp) {
                const std::string f = std::string(tp) + ".L" + std::to_string(L0_) + ".u32";
                pick_trace_ = std::fopen(f.c_str(), "wb");
                std::fprintf(stderr, "[ds41 tier] IE_DS41_PICK_TRACE: the experts of decode steps, layers [%u, %u) -> %s%s\n", L0_, L0_ + nL_, f.c_str(), pick_trace_ ? "" : " (could not be opened)");
            }
        }
        if (pick_trace_) {
            std::vector<uint32_t> rec; rec.reserve(occ.size() + mm.size() + 1); rec.push_back(0xFFFF0000u | T);
            for (uint32_t e = 0; e < E; ++e) if (off[e + 1] > off[e] && tier_[l][e] != 3)
                rec.push_back((L << 16) | (cache_.is_resident(l, e) ? 1u << 14 : 0u) | (uint32_t(tier_[l][e]) << 12) | e);
            std::fwrite(rec.data(), 4, rec.size(), pick_trace_);
        }
    }
    if (alien && !ep_import_) { std::copy_n(bws_.pk.weights_packed.data(), TK, h_w_pk2_); q.memcpy(bws_.w_pk, h_w_pk2_, TK * 4); }
    // ---- the decode miss path: a share of the pinned MISSES goes to the CPU worker, concurrently
    bool cpu_leg = false; std::chrono::steady_clock::time_point tc{};
    if (cpu_.on && T <= cpu_.max_rows()) {   // Phase 20 (docs/49): in both modes -- the CPU rows land in the packed workspace like the GPU's
        std::vector<uint32_t> miss;
        for (uint32_t e : occ) if (tier_[l][e] == 1 && !cache_.is_resident(l, e)) miss.push_back(e);
        // Phase 59 (docs/98): a multi-row step sends the experts with the MOST rows over PCIe (a transfer costs the same
        // per expert, the CPU per row) and keeps the rest; one row keeps the Phase 20 order and share exactly
        if ((adaptive_ || exchange_) && T <= CpuMiss::kMaxRows && !heat_.empty()) {   // the uploads go to the experts used most lately (they stay resident): the order below keeps ties
            const float* ht = heat_.data() + size_t(l) * E;
            std::stable_sort(miss.begin(), miss.end(), [&](uint32_t a, uint32_t b) { return ht[a] > ht[b]; });
        }
        if (T > 1) std::stable_sort(miss.begin(), miss.end(), [&](uint32_t a, uint32_t b) { return off[a + 1] - off[a] > off[b + 1] - off[b]; });
        uint32_t n_pcie = uint32_t(std::lround((T > 1 ? cpu_.qstar_multi : cpu_.qstar) * double(miss.size())));
        if (T > CpuMiss::kMaxRows) {   // a continuation chunk: the fewest transfers whose time covers the CPU's remaining rows
            const double w = double(cpu_.qstar_cont) / std::max(1e-6, 1.0 - double(cpu_.qstar_cont));   // a row's CPU time, in transfers
            auto rows_of = [&](uint32_t e) { return uint64_t(off[e + 1] - off[e]); };
            uint64_t rest = 0; for (uint32_t e : miss) rest += rows_of(e);
            uint32_t k = 0;
            while (k < miss.size() && double(k) < double(rest) * w) rest -= rows_of(miss[k++]);
            if (k > 0 && double(rest + rows_of(miss[k - 1])) * w < double(k)) --k;   // one transfer fewer is the lower maximum
            n_pcie = k;
        }
        if (miss.size() > n_pcie) {
            cpu_.work.clear();
            for (size_t i = n_pcie; i < miss.size(); ++i) {
                const uint32_t e = miss[i];
                for (uint32_t rrow = off[e]; rrow < off[e + 1]; ++rrow)      // every packed row routed to it; the weight stays real
                    cpu_.work.push_back({arena_.slot(l, e), rrow, uint32_t(bws_.pk.sorted_idx[rrow])});
                occ.erase(std::find(occ.begin(), occ.end(), e));
            }
            cpu_.limit = swiglu_limit;
            if (!x_on_host) q.memcpy(cpu_.x, x, size_t(T) * H * 4).wait();      // the activations, host side (staged: already there)
            cpu_.f32 = T > CpuMiss::kMaxRows || src_.fp32_out;   // the rows the XMX route's fp32 scatter reads
            if (cpu_.f32 && !cpu_.h_rows32) return "tier: the CPU leg has no fp32 row staging";
            { std::lock_guard<std::mutex> lk(cpu_.mu); cpu_.pending = true; cpu_.done = false;
              cpu_.done_a.store(false, std::memory_order_relaxed); cpu_.pending_a.store(true, std::memory_order_release); }
            cpu_.cv.notify_all();
            cpu_leg = true; tc = std::chrono::steady_clock::now();
            st_.experts_cpu = uint32_t(cpu_.work.size());
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    st_.ms_prep = ms_since(t0);
    uint8_t* mm_dev = nullptr; std::string mm_err;
    // IE_DS41_PROMOTE: this step's NVMe experts that have been used more lately than the layer's coldest RAM experts take
    // those homes. The reader copies the bytes (it holds them staged); the tiers and the arena's map change when this
    // call is over (ApplyPromos, destroyed after the reader has been joined), so the call itself runs on the old ones.
    std::vector<Promo> promos;
    struct ApplyPromos { Ds41ExpertTier& t; uint32_t l; std::vector<Promo>& p;
        ~ApplyPromos() { for (auto& m : p) if (m.done && t.arena_.move_home(l, m.y, m.x)) { t.tier_[l][m.x] = 1; t.tier_[l][m.y] = 2; ++t.promoted_; } } } apply_promos{*this, l, promos};
    if (promote_ && T <= CpuMiss::kMaxRows && !mm.empty() && !heat_.empty()) {
        const float* ht = heat_.data() + size_t(l) * E;
        std::vector<uint32_t> cold;
        for (uint32_t e = 0; e < E; ++e)
            if (tier_[l][e] == 1 && off[e + 1] == off[e] && !cache_.is_resident(l, e) && arena_.slot(l, e)) cold.push_back(e);
        const size_t k = std::min(cold.size(), mm.size());
        std::partial_sort(cold.begin(), cold.begin() + k, cold.end(), [&](uint32_t a, uint32_t b) { return ht[a] < ht[b]; });
        std::vector<uint32_t> hot(mm); std::sort(hot.begin(), hot.end(), [&](uint32_t a, uint32_t b) { return ht[a] > ht[b]; });
        for (size_t i = 0; i < k && ht[hot[i]] > ht[cold[i]]; ++i) promos.push_back({hot[i], cold[i], arena_.slot(l, cold[i]), false});
    }
    int reader = -1;                                      // the persistent reader running this call's fill, or none
    struct WaitAtExit { Ds41ExpertTier& t; int& w; ~WaitAtExit() { if (w >= 0) t.mm_reader_wait(w); } } join_guard{*this, reader};   // gate 8b finding 4
    if (!mm.empty()) {
        const size_t need = mm.size() * lay_.bytes;
        if (need > mm_dev_cap_) {
            // #54 (docs/deepseek41/104): sycl::free is not ordered against any queue, so the old bank goes only once
            // nothing can reach it: the mmap group's GEMMs read it on `q`, the fill's DMAs write it on dq_. A successful
            // moe() already returns with both drained, so on that path these waits find idle queues (and a regrow is
            // rare: the bank only grows); they make the invariant hold here instead of in every earlier exit -- an error
            // return between the mmap group's launches leaves its GEMMs queued.
            q.wait();
            if (dq_) dq_->wait();
            if (mm_dev_) sycl::free(mm_dev_, q);
            mm_dev_ = sycl::malloc_device<uint8_t>(need, q); mm_dev_cap_ = mm_dev_ ? need : 0;
            if (!mm_dev_) return "tier mmap: device alloc failed";
        }
        mm_dev = mm_dev_;
        // Phase 20 (docs/52): the core partition confines the host thread -- and every thread it spawns -- to the
        // P-cores; at prefill the readers are the work, so they are spawned with every core allowed (T = 1 keeps
        // the partition: the CPU leg's team owns the E-cores then)
        cpu_set_t saved_aff; bool relax = false;
        if (cpu_.on && !cpu_leg && T > CpuMiss::kMaxRows && sched_getaffinity(0, sizeof saved_aff, &saved_aff) == 0) {   // a continuation with the leg keeps it too   // a decode step (<= kMaxRows rows) keeps the partition: the CPU leg's team owns the E-cores
            cpu_set_t all; CPU_ZERO(&all); const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            for (long c = 0; c < ncpu && c < CPU_SETSIZE; ++c) CPU_SET(int(c), &all);
            relax = sched_setaffinity(0, sizeof all, &all) == 0;
        }
        // the persistent reader for this call's affinity: [1] all cores (relaxed above), [0] the caller's partition
        reader = relax ? 1 : 0;
        mm_reader_post(reader, [&] {
            try {
                sycl::queue& dq = *dq_;
                std::vector<sycl::event> inflight(mm_stage_slots_);
                double read_ms = 0;
                std::vector<uint64_t> ns_read(kReaders, 0), ns_perm(kReaders, 0);   // per reader thread
                std::atomic<uint32_t> n_file{0};                                       // experts filled from the expert file
                for (size_t b0 = 0; b0 < mm.size(); b0 += kReaders) {
                    const size_t bn = std::min<size_t>(kReaders, mm.size() - b0);
                    for (size_t i = 0; i < bn; ++i) inflight[(b0 + i) % mm_stage_slots_].wait();   // those slots' previous DMAs are done
                    const auto tr = std::chrono::steady_clock::now();
                    // decode (Phase 11): a batch of one or two experts is split into slices so every
                    // reader thread reads and permutes a part of each -- ~6 ms per expert on one thread
                    const uint32_t ns = uint32_t(bn) < kReaders ? kReaders / uint32_t(bn) : 1u;
                    const auto err = parallel_fill(uint32_t(bn) * ns, [&](uint32_t j, uint32_t th) -> std::string {
                        const uint32_t i = j / ns, sl = j % ns, e = mm[b0 + i];
                        const uint64_t foff = mm_file_off_.empty() ? 0 : mm_file_off_[size_t(l) * E_ + e];
                        if (foff) {   // Phase 15 C2: one direct pread into the (imported) staging slot, no bounce, no permute
                            if (auto er = ds41_slot_pread_file(mm_file_fd_, foff, mm_stage_[(b0 + i) % mm_stage_slots_], lay_.bytes, sl, ns, &ns_read[th]); !er.empty())
                                return "tier mmap file (expert " + std::to_string(e) + ", slice " + std::to_string(sl) + "): " + er;
                            if (sl == 0) n_file.fetch_add(1);
                            return {};
                        }
                        if (auto er = ds41_slot_pack_pread(lay_, *src_.store, Lw.exp_w1[e], Lw.exp_w3[e], Lw.exp_w2[e], mm_stage_[(b0 + i) % mm_stage_slots_], bounce_[th],
                                                           &ns_read[th], &ns_perm[th], sl, ns); !er.empty())
                            return "tier mmap pack (expert " + std::to_string(e) + ", slice " + std::to_string(sl) + "): " + er;
                        return {};
                    });
                    if (!err.empty()) { mm_err = err; break; }
                    read_ms += ms_since(tr);
                    for (size_t i = 0; i < bn; ++i) {
                        const size_t sl = (b0 + i) % mm_stage_slots_;
                        inflight[sl] = dq.memcpy(mm_dev + (b0 + i) * lay_.bytes, mm_stage_[sl], lay_.bytes);
                    }
                    for (size_t i = 0; i < bn; ++i)   // promotions: the staged bytes into their RAM homes, beside the DMAs
                        for (auto& pm : promos) if (pm.x == mm[b0 + i]) { std::memcpy(pm.home, mm_stage_[(b0 + i) % mm_stage_slots_], lay_.bytes); pm.done = true; }
                }
                for (auto& ev : inflight) ev.wait();
                dq.wait_and_throw();
                st_.ms_mmap_pack = read_ms;                   // the host read+permute batches, wall (DMAs overlap the next batch)
                uint64_t sr = 0, sp = 0; for (uint32_t t = 0; t < kReaders; ++t) { sr += ns_read[t]; sp += ns_perm[t]; }
                st_.ms_mmap_read = double(sr) / 1e6 / kReaders; st_.ms_mmap_permute = double(sp) / 1e6 / kReaders;
                st_.bytes_mmap_to_vram = uint64_t(mm.size()) * lay_.bytes;
                st_.experts_mmap = uint32_t(mm.size()); st_.experts_mmap_file = n_file.load();
                st_.ms_mmap = ms_since(t1);
            } catch (const std::exception& ex) { mm_err = std::string("tier mmap reader: ") + ex.what(); }
        });
        if (relax) sched_setaffinity(0, sizeof saved_aff, &saved_aff);   // the host thread back on its partition
    }

    // ---- groups: consecutive runs of the static/pinned occupied experts whose PINNED members
    // fit the stream slots. EVERY pinned expert in a group holds a stream slot for the group's
    // duration -- a hit that is already resident keeps its slot in-use just as a miss does --
    // so the cap counts all of them, not only the misses. (The first version counted misses
    // alone; on a warm second call the hits filled the partition and the misses had nowhere
    // to land.) Two groups are live at once under the fetch pipeline (group g+1's H2D lands
    // while group g's GEMMs read their slots), so a group may claim at most
    // pipelined_group_cap() -- half the streaming partition. With too few evictable slots to
    // double-buffer, fall back to the serial shape and the full partition.
    const auto t2 = std::chrono::steady_clock::now();
    st_.ms_spawn = ms_since(t1);                          // the transient bank's alloc + the reader's start
    // adaptive residency: a prefill's misses stay inside the layer's coldest `adapt_pool_` slots (Ds4ExpertCache scope)
    const bool scoped = adaptive_ && T > CpuMiss::kMaxRows;
    struct ScopeGuard { Ds4ExpertCache& c; bool on; ~ScopeGuard() { if (on) c.scope_off(); } } scope_guard{cache_, scoped};
    if (scoped) { cache_.acquire(l, nullptr, 0, nullptr); cache_.scope_coldest(l, adapt_pool_); }   // (the last call's compute is drained: its marks protect nothing)
    const bool pipe = cache_.pipelined_group_cap() != 0;
    const uint32_t cap = scoped ? adapt_pool_ / 2 : pipe ? cache_.pipelined_group_cap() : cache_.stream_slots();
    std::vector<uint32_t> gb{0};
    { uint32_t need = 0;
      for (uint32_t i = 0; i < occ.size(); ++i) {
          const bool takes_slot = tier_[l][occ[i]] == 1 && !(scoped && cache_.resident_outside_scope(l, occ[i]));
          if (takes_slot && need == cap) { gb.push_back(i); need = 0; }
          if (takes_slot) ++need;
      }
      gb.push_back(uint32_t(occ.size())); }
    const size_t NG = occ.empty() ? 0 : gb.size() - 1;
    auto* xq8 = static_cast<block_q8_1x*>(bws_.xp_q8);
    auto* hq8 = static_cast<block_q8_1x*>(bws_.h_q8);
    // DSpark P2 (docs/deepseek41/55): a multi-row decode step (2..8 rows) runs an expert shared by several rows as one
    // job PER ROW, so every row takes the one-row job's arithmetic (the grouped GEMM's M-tile changes the summation
    // otherwise): bit-identical to T one-row steps; the expert's slot is read once per row from VRAM (a decode-only cost)
    const bool row_jobs = T >= 2 && T <= 8;
    // Phase 42 (docs/deepseek41/82): the PREFILL groups (T > 8 rows: strips of a chunk, never a decode or DSpark
    // step) take the fused MXFP4 -> XMX route -- W4A16 with fp32 accumulation, the route DS4's model has run since
    // 2026-08-09 on a PPL gate that measured it better than the int-dot W4A8 kernel and 4-10x faster. gate/up land
    // fp32 in g_f/u_f, the fp32 -> fp16 SwiGLU feeds down as fp16 rows, down lands fp32 in y_f32 and the fp32
    // scatter applies the routing weights. Decode (T = 1, the CPU leg) and DSpark rows (2..8, per-row int-dot jobs)
    // are untouched bit for bit. IE_DS4_EXPERT_XMX=0 keeps the int-dot route everywhere; an EP tier keeps it too
    // (its rows are exported as fp16 from yp).
    // OPT-IN (IE_DS41_PREFILL_XMX=1) after the Phase 42 gate: +8-14 % prefill and better per-layer bars, but the
    // decode test's own-router flip at a 4.6e-3 margin (above its 3e-3 near-tie bar) and the cont test's
    // chunks-of-16 arm (a W4A16 chunk against W4A8 one-token steps) miss their bars as written -- the founder's call.
    // DEFAULT ON since 2026-09-17 (founder decision on docs/83's perplexity: +0.0022 nats, t = 1.81; +5-8 % prefill on the
    // pipelined stack). IE_DS41_PREFILL_XMX=0 restores the int-dot W4A8 route.
    static const bool prefill_xmx = [] { const char* e = std::getenv("IE_DS41_PREFILL_XMX"); return !(e && *e && std::string(e) == "0"); }();
    const bool xmx = prefill_xmx && ds4_expert_xmx_on() && T > 8 && !ep_export_ && !ep_import_ && bws_.g_f && bws_.u_f && bws_.y_f32;
    // Ds41ExpertSource::fp32_out (MiMo-V2.6): the int-dot route's down rows land fp32 in y_f32 too (DS4GemmJob::y32),
    // so every call scatters from fp32 -- the XMX route already does
    const bool f32_rows = xmx || src_.fp32_out;
    if (src_.fp32_out && (!bws_.y_f32 || ep_export_ || ep_import_)) return "tier: fp32_out needs the fp32 row workspace and no expert parallel";
    // #74 (Ds41ExpertSource::f16_rescale): both GPU routes store the SwiGLU products fp16 (the XMX route from fp32 gate / up,
    // the int-dot route from fp16 ones); a row that overflowed is rescaled and its weight scaled back in the fp32 scatter
    // (fp32_out puts the int-dot route's rows through it too). Every packed row starts unscaled
    const bool rescale = row_shift_ && f32_rows;
    if (rescale) q.memset(row_shift_, 0, size_t(TK) * 4);
    static thread_local std::vector<DS4XmxGemmJob> xmx_jobs;
    auto push_job = [&](const DS4ExpertBank& bank, uint32_t n_e, const void* x_in, uint32_t x_row_blocks, sycl::half* out, uint32_t out_stride, uint32_t o,
                        float* out32 = nullptr) {   // out32: fp32 rows instead of `out` (fp32_out's down jobs)
        if (!row_jobs || n_e <= 1) { bws_.jobs.push_back({bank, 0, n_e, x_in, out32 ? nullptr : out, o, out32}); return; }
        for (uint32_t r = 0; r < n_e; ++r) bws_.jobs.push_back({bank, 0, 1u, static_cast<const block_q8_1x*>(x_in) + uint64_t(r) * x_row_blocks,
                                                               out32 ? nullptr : out + uint64_t(r) * out_stride, o + r,
                                                               out32 ? out32 + uint64_t(r) * out_stride : nullptr});
    };
    // THE FETCH PIPELINE (V4's, measured 1.8-1.9x on this box): group g+1's acquire is issued
    // BEFORE group g's GEMMs, so the copy engine and the EUs overlap instead of alternating.
    // acquire_pipelined keeps the previous group's slots protected; the drain at the end of each
    // group is what makes issuing g+2 safe. Serial `acquire` when the partition cannot double-buffer.
    std::vector<std::vector<int32_t>>  gids(NG);
    std::vector<std::vector<uint32_t>> gslot(NG);
    std::vector<sycl::event>           gev(NG);
    std::string gerr;
    auto issue = [&](size_t g) {
        for (uint32_t i = gb[g]; i < gb[g + 1]; ++i) gids[g].push_back(int32_t(occ[i]));
        gslot[g].assign(gids[g].size(), kDs4NoSlot);
        if (!gids[g].empty())
            gev[g] = pipe ? cache_.acquire_pipelined(l, gids[g].data(), uint32_t(gids[g].size()), gslot[g].data())
                          : cache_.acquire(l, gids[g].data(), uint32_t(gids[g].size()), gslot[g].data());
        for (size_t i = 0; i < gslot[g].size(); ++i)
            if (gslot[g][i] == kDs4NoSlot && gerr.empty())
                gerr = "tier: expert " + std::to_string(gids[g][i]) + " has no VRAM slot after acquire";
    };
    auto fail = [&](const std::string& e) { if (reader >= 0) { mm_reader_wait(reader); reader = -1; } return e; };
    if (NG) issue(0);
    if (pre_groups_) pre_groups_();                       // Phase 18: the caller's work under group 0's DMAs
    for (size_t g = 0; g < NG; ++g) {
        if (pipe && g + 1 < NG) issue(g + 1);            // overlaps the compute below
        if (!gerr.empty()) return fail(gerr);
        std::unordered_map<int32_t, uint32_t> slot_of;
        for (size_t i = 0; i < gids[g].size(); ++i) {
            slot_of[gids[g][i]] = gslot[g][i];
            if (tier_[l][gids[g][i]] == 0) ++st_.experts_static; else ++st_.experts_pinned;
        }
        sycl::event fetched = gev[g];
        if (profile_wait) {
            // Isolate the fill that is still outstanding when this group can run.
            q.wait_and_throw();
            if (fetched.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
                const auto start = std::chrono::steady_clock::now();
                fetched.wait_and_throw();
                upload_wait_ms += ms_since(start);
            }
        }
        q.submit([&](sycl::handler& h) { h.depends_on(fetched); h.single_task([] {}); });
        // gate + up jobs
        bws_.jobs.clear(); xmx_jobs.clear();
        for (uint32_t i = gb[g]; i < gb[g + 1]; ++i) {
            const uint32_t e = occ[i]; const uint32_t o = off[e], n_e = off[e + 1] - o;
            const void* xe = xq8 + uint64_t(o) * (H / 32);
            void* base = cache_.slot_ptr(l, slot_of[int32_t(e)]);
            if (xmx) {
                xmx_jobs.push_back({ds4_slot_bank(lay_.gate, base), 0, n_e, o, bws_.g_f + uint64_t(o) * EF});
                xmx_jobs.push_back({ds4_slot_bank(lay_.up,   base), 0, n_e, o, bws_.u_f + uint64_t(o) * EF});
                continue;
            }
            push_job(ds4_slot_bank(lay_.gate, base), n_e, xe, H / 32, bws_.g_h + uint64_t(o) * EF, EF, o);
            push_job(ds4_slot_bank(lay_.up,   base), n_e, xe, H / 32, bws_.u_h + uint64_t(o) * EF, EF, o);
        }
        if (xmx) { if (auto e = ds4_expert_gemm_xmx_grouped(q, xmx_jobs.data(), uint32_t(xmx_jobs.size()), bws_.xp, H, bws_.w16, bws_.w16_cap); !e.empty()) return fail("tier gate/up (xmx): " + e); }
        else if (auto e = ds4_expert_gemm_q8_grouped(q, bws_.jobs.data(), uint32_t(bws_.jobs.size()), bws_.grp); !e.empty()) return fail("tier gate/up: " + e);
        // The group's packed rows are contiguous in expert order; an mmap expert's rows that
        // fall inside the range get a throwaway activation here that its own group below
        // recomputes -- never read in between.
        const uint32_t r0 = off[occ[gb[g]]], nr = off[occ[gb[g + 1] - 1] + 1] - r0;
        const uint64_t HN = uint64_t(nr) * EF;
        if (xmx) {
            ds4_swiglu_clamped_to_f16(q, bws_.g_f + uint64_t(r0) * EF, bws_.u_f + uint64_t(r0) * EF, bws_.h_h + uint64_t(r0) * EF, HN, swiglu_limit);
            if (rescale)   // #74: rows whose fp16 products overflowed, rescaled (the group's other rows untouched)
                ds4_swiglu_f16_rescale_overflow(q, bws_.g_f + uint64_t(r0) * EF, bws_.u_f + uint64_t(r0) * EF, bws_.h_h + uint64_t(r0) * EF, row_shift_ + r0, nr, EF, swiglu_limit);
        } else {
        ds4_swiglu_clamped_h(q, bws_.g_h + uint64_t(r0) * EF, bws_.u_h + uint64_t(r0) * EF, bws_.h_h + uint64_t(r0) * EF, HN, swiglu_limit);
        if (rescale) ds4_swiglu_h_rescale_overflow(q, bws_.g_h + uint64_t(r0) * EF, bws_.u_h + uint64_t(r0) * EF, bws_.h_h + uint64_t(r0) * EF, row_shift_ + r0, nr, EF, swiglu_limit);
        quantize_q8_1(q, bws_.h_h + uint64_t(r0) * EF, hq8 + uint64_t(r0) * (EF / 32), uint32_t(HN));
        }
        // down jobs
        bws_.jobs.clear(); xmx_jobs.clear();
        for (uint32_t i = gb[g]; i < gb[g + 1]; ++i) {
            const uint32_t e = occ[i]; const uint32_t o = off[e], n_e = off[e + 1] - o;
            const void* he = hq8 + uint64_t(o) * (EF / 32);
            if (xmx) { xmx_jobs.push_back({ds4_slot_bank(lay_.down, cache_.slot_ptr(l, slot_of[int32_t(e)])), 0, n_e, o, bws_.y_f32 + uint64_t(o) * H}); continue; }
            push_job(ds4_slot_bank(lay_.down, cache_.slot_ptr(l, slot_of[int32_t(e)])), n_e, he, EF / 32, static_cast<sycl::half*>(bws_.yp) + uint64_t(o) * H, H, o,
                     src_.fp32_out ? bws_.y_f32 + uint64_t(o) * H : nullptr);
        }
        if (xmx) { if (auto e = ds4_expert_gemm_xmx_grouped(q, xmx_jobs.data(), uint32_t(xmx_jobs.size()), bws_.h_h, EF, bws_.w16, bws_.w16_cap); !e.empty()) return fail("tier down (xmx): " + e); }
        else if (auto e = ds4_expert_gemm_q8_grouped(q, bws_.jobs.data(), uint32_t(bws_.jobs.size()), bws_.grp); !e.empty()) return fail("tier down: " + e);
        // the drain: group g's slots are free for group g+2's fetch. The LAST group's is not needed for that, and the
        // scatter's wait below covers its kernels (the queue is in order), so the CPU rows and the scatter go in behind it
        // without a round trip -- 2026-10-20, the same launches in the same order
        if (g + 1 < NG) q.wait_and_throw();
        if (!pipe && g + 1 < NG) issue(g + 1);
    }
    st_.ms_groups = ms_since(t2);
    if (pf_req_n_) { prefetch(pf_req_L_, pf_req_ids_, pf_req_n_, pf_req_cap_); pf_req_n_ = 0; }   // behind this layer's own uploads

    // ---- the mmap group: after the fill has landed (the reader waited on its own queue) ----
    // In the profiling run, charge only the part of the disk/CPU joins left after GPU work.
    if (profile_wait && (reader >= 0 || cpu_leg)) q.wait_and_throw();
    const bool waited_for_reader = reader >= 0;
    const auto tj = std::chrono::steady_clock::now();
    if (reader >= 0) { mm_reader_wait(reader); reader = -1; }
    st_.ms_join = ms_since(tj);                           // the fill's excess over the groups, when it is the longer leg
    if (!mm_err.empty()) return mm_err;
    const auto t3 = std::chrono::steady_clock::now();
    if (!mm.empty()) {
        auto mm_bank = [&](const Ds4MatPlanes& pl, size_t i) { return ds4_slot_bank(pl, mm_dev + i * lay_.bytes); };
        bws_.jobs.clear(); xmx_jobs.clear();
        for (size_t p = 0; p < mm.size(); ++p) {
            const uint32_t e = mm[p]; const uint32_t o = off[e], n_e = off[e + 1] - o;
            const void* xe = xq8 + uint64_t(o) * (H / 32);
            if (xmx) {
                xmx_jobs.push_back({mm_bank(lay_.gate, p), 0, n_e, o, bws_.g_f + uint64_t(o) * EF});
                xmx_jobs.push_back({mm_bank(lay_.up,   p), 0, n_e, o, bws_.u_f + uint64_t(o) * EF});
                continue;
            }
            push_job(mm_bank(lay_.gate, p), n_e, xe, H / 32, bws_.g_h + uint64_t(o) * EF, EF, o);
            push_job(mm_bank(lay_.up,   p), n_e, xe, H / 32, bws_.u_h + uint64_t(o) * EF, EF, o);
        }
        if (xmx) { if (auto e = ds4_expert_gemm_xmx_grouped(q, xmx_jobs.data(), uint32_t(xmx_jobs.size()), bws_.xp, H, bws_.w16, bws_.w16_cap); !e.empty()) return fail("tier mmap gate/up (xmx): " + e); }
        else if (auto e = ds4_expert_gemm_q8_grouped(q, bws_.jobs.data(), uint32_t(bws_.jobs.size()), bws_.grp); !e.empty()) return fail("tier mmap gate/up: " + e);
        for (size_t p = 0; p < mm.size(); ++p) {          // these rows are scattered: per expert
            const uint32_t e = mm[p]; const uint32_t o = off[e], n_e = off[e + 1] - o;
            const uint64_t HN = uint64_t(n_e) * EF;
            if (xmx) {
                ds4_swiglu_clamped_to_f16(q, bws_.g_f + uint64_t(o) * EF, bws_.u_f + uint64_t(o) * EF, bws_.h_h + uint64_t(o) * EF, HN, swiglu_limit);
                if (rescale) ds4_swiglu_f16_rescale_overflow(q, bws_.g_f + uint64_t(o) * EF, bws_.u_f + uint64_t(o) * EF, bws_.h_h + uint64_t(o) * EF, row_shift_ + o, n_e, EF, swiglu_limit);
                continue;
            }
            ds4_swiglu_clamped_h(q, bws_.g_h + uint64_t(o) * EF, bws_.u_h + uint64_t(o) * EF, bws_.h_h + uint64_t(o) * EF, HN, swiglu_limit);
            if (rescale) ds4_swiglu_h_rescale_overflow(q, bws_.g_h + uint64_t(o) * EF, bws_.u_h + uint64_t(o) * EF, bws_.h_h + uint64_t(o) * EF, row_shift_ + o, n_e, EF, swiglu_limit);
            quantize_q8_1(q, bws_.h_h + uint64_t(o) * EF, hq8 + uint64_t(o) * (EF / 32), uint32_t(HN));
        }
        bws_.jobs.clear(); xmx_jobs.clear();
        for (size_t p = 0; p < mm.size(); ++p) {
            const uint32_t e = mm[p]; const uint32_t o = off[e], n_e = off[e + 1] - o;
            if (xmx) { xmx_jobs.push_back({mm_bank(lay_.down, p), 0, n_e, o, bws_.y_f32 + uint64_t(o) * H}); continue; }
            push_job(mm_bank(lay_.down, p), n_e, hq8 + uint64_t(o) * (EF / 32), EF / 32, static_cast<sycl::half*>(bws_.yp) + uint64_t(o) * H, H, o,
                     src_.fp32_out ? bws_.y_f32 + uint64_t(o) * H : nullptr);
        }
        if (xmx) { if (auto e = ds4_expert_gemm_xmx_grouped(q, xmx_jobs.data(), uint32_t(xmx_jobs.size()), bws_.h_h, EF, bws_.w16, bws_.w16_cap); !e.empty()) return fail("tier mmap down (xmx): " + e); }
        else if (auto e = ds4_expert_gemm_q8_grouped(q, bws_.jobs.data(), uint32_t(bws_.jobs.size()), bws_.grp); !e.empty()) return fail("tier mmap down: " + e);
        q.wait_and_throw();
        st_.ms_mmap_group = ms_since(t3);
    }
    const auto t4 = std::chrono::steady_clock::now();
    if (cpu_leg) {   // Phase 20: the CPU experts' rows land in their packed positions before the export wait / the scatter
        cpu_spin(cpu_.done_a);   // B66: the leg usually ends within the spin; else the cv sleep below
        { std::unique_lock<std::mutex> lk(cpu_.mu); cpu_.cv.wait(lk, [&] { return cpu_.done; }); }
        if (profile_wait) cpu_wait_ms = ms_since(t4);
        st_.ms_cpu = ms_since(tc); st_.ms_cpu_work = cpu_.work_ms; st_.cpu_runs = cpu_.runs;
        for (size_t i = 0; i < cpu_.work.size();) {          // one copy per run of consecutive packed rows (an expert's rows at least)
            size_t j = i + 1; while (j < cpu_.work.size() && cpu_.work[j].row == cpu_.work[j - 1].row + 1) ++j;
            if (f32_rows) q.memcpy(bws_.y_f32 + uint64_t(cpu_.work[i].row) * H, cpu_.h_rows32 + i * H, (j - i) * H * 4);   // the fp32 scatter reads y_f32
            else q.memcpy(static_cast<sycl::half*>(bws_.yp) + uint64_t(cpu_.work[i].row) * H, cpu_.h_rows + i * H, (j - i) * H * 2);
            // #74: a CPU row is exact fp32 -- a group's rescale may have scanned its stale slot of h_h (a group's SwiGLU spans
            // the packed rows between its experts), so its shift goes back to 0
            if (rescale) q.memset(row_shift_ + cpu_.work[i].row, 0, (j - i) * 4);
            i = j;
        }
    }
    if (ep_export_) { q.wait(); }                                                         // the rows are the product; no scatter
    else {
        if (ep_import_) if (auto e = ep_import_(q, static_cast<sycl::half*>(bws_.yp), TK); !e.empty()) return "tier ep import: " + e;
        if (rescale) ds4_scale_pow2_rows(q, bws_.w_pk, row_shift_, TK);   // #74: a rescaled row's weight x 2^k
        if (f32_rows) ds4_expert_scatter_accum_f32(q, bws_.y_f32, bws_.tk2p, bws_.w_pk, y, T, K, H).wait();
        else ds4_expert_scatter_accum(q, bws_.yp, bws_.tk2p, bws_.w_pk, y, T, K, H).wait();
    }
    if (exchange_ && xchg_cool_.size() != nL_) xchg_cool_.assign(nL_, 0);
    if (exchange_ && T <= CpuMiss::kMaxRows && xchg_cool_[l] > 0) --xchg_cool_[l];
    else if (exchange_ && T <= CpuMiss::kMaxRows && !ep_export_ && !heat_.empty()) {   // (the compute queue is drained: the scatter's wait)
        const float* ht = heat_.data() + size_t(l) * E; const float inc = heat_inc_[l];
        int32_t P = -1, S = -1;
        for (uint32_t e = 0; e < E; ++e) {
            const bool used = off[e + 1] > off[e];
            if (used && tier_[l][e] == 1 && cache_.is_resident(l, e) && !cache_.is_static(l, e) && arena_.slot(l, e)) { if (P < 0 || ht[e] > ht[P]) P = int32_t(e); }
            else if (!used && tier_[l][e] == 0 && cache_.is_static(l, e)) { if (S < 0 || ht[e] < ht[S]) S = int32_t(e); }
        }
        if (P >= 0 && S >= 0 && ht[P] > 4.0f * ht[S] + inc) {
            sycl::event xe;
            if (cache_.exchange_static(l, uint32_t(P), uint32_t(S), arena_.slot(l, uint32_t(P)), &xe) && arena_.move_home(l, uint32_t(P), uint32_t(S))) {
                if (xchg_ev_.size() != nL_) { xchg_ev_.assign(nL_, sycl::event{}); xchg_pending_.assign(nL_, 0); }
                tier_[l][P] = 0; tier_[l][S] = 1; xchg_ev_[l] = xe; xchg_pending_[l] = 1; ++exchanged_; xchg_cool_[l] = 8;
            }
        }
    }
    if (profile_wait)
        std::fprintf(stderr, "[ds41 miss wait] layer=%u upload_ms=%.4f disk_join_ms=%.4f cpu_join_ms=%.4f exchange_join_ms=%.4f prefetch_join_ms=%.4f cpu_experts=%u disk_experts=%u\n",
                     L, upload_wait_ms, waited_for_reader ? st_.ms_join : 0.0, cpu_wait_ms, exchange_wait_ms, prefetch_wait_ms,
                     st_.experts_cpu, st_.experts_mmap);
    st_.ms_tail = ms_since(t4);
    st_.bytes_pinned_to_vram = cache_.stats().bytes_fetched - fetched0;      // actual: a hit in a stream slot moves nothing
    st_.stream_hits = uint32_t(cache_.stats().stream_hits - shits0);
    st_.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return {};
}

}  // namespace ie
