// src/model/qwen4exp.cpp — Qwen3.8-Flash-Next (`qwen4exp`) loader (v0).
//
// Placement contract in include/ie/qwen4exp.hpp; op ground truth in
// docs/qwen4/1*.md. This translation unit is LOAD ONLY — the forward lands on
// top of it (campaign P2) so the placement can gate first (alpha-omega).

#include "ie/qwen4exp.hpp"
#include "ie/qwen4_route.hpp"
#include "ie/qwen4_prefill_wave.hpp"
#include <chrono>
#include <sys/mman.h>
#include <unordered_map>
#include <mutex>

#include "ie/dequant_ref.hpp"
#include "ie/dtype.hpp"
#include "ie/ops.hpp"
#include "ie/prefill_gemm.hpp"

#include <thread>
#include "ie/quant_blocks.hpp"
#include "ie/qwen4_hc.hpp"
#include "ie/deepseek4_attn.hpp"
#include "ie/gemv_q8_soa_v2.hpp"   // P4 B37: the v2 int-dot GEMV selectors
#include "ie/kernel_profiler.hpp"
#include "ie/qwen4_quant.hpp"
#include "ie/q4e_lanes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <utility>

namespace ie {

namespace {

// Device routing helpers (the header's DevRoute note). Default ON since gate 41 (adaptive: two cards 47.05 -> 49.66 tok/s, a
// cold one-card cache stays on the host); IE_Q4E_DEV_ROUTE=0 = the host routing with route_from_logits, as before.
static bool q4e_dev_route() {
    static const bool on = [] { const char* v = std::getenv("IE_Q4E_DEV_ROUTE"); return !(v && v[0] == '0'); }();
    return on;
}
// IE_Q4E_ROUTER_DUMP=<file> (2026-11-08): the host-routed decode / verify rows' F16 router logits appended to <file> (rows x
// n_experts halves, at most IE_Q4E_ROUTER_DUMP_ROWS rows, default 40000) -- ie-qwen4-route-test's real-row input: device vs
// host routing bit for bit, and how often today's route_from_logits picks a different set.
static void q4e_router_dump(const sycl::half* r16, uint32_t rows, uint32_t E) {
    static FILE* f = [] { const char* p = std::getenv("IE_Q4E_ROUTER_DUMP"); return p ? std::fopen(p, "wb") : nullptr; }();
    static uint64_t left = [] {
        const char* m = std::getenv("IE_Q4E_ROUTER_DUMP_ROWS");
        return m ? std::strtoull(m, nullptr, 10) : 40000ull;
    }();
    if (!f || !left) return;
    const uint64_t n = std::min<uint64_t>(rows, left);
    std::fwrite(r16, sizeof(sycl::half), n * E, f);
    std::fflush(f);
    left -= n;
}
// qwen4_route_host as the host path's pick list (ascending id, the weights): the device routing's numerics bit for bit.
static void q4e_route_host_pairs(const sycl::half* row, uint32_t E, uint32_t k, std::vector<std::pair<uint32_t, float>>& out) {
    int32_t ids[kQwen4RouteMaxK];
    float w[kQwen4RouteMaxK];
    qwen4_route_host(row, E, k, ids, w);
    out.clear();
    for (uint32_t j = 0; j < k; ++j) out.emplace_back(uint32_t(ids[j]), w[j]);
}
// The switches whose paths need the host's picks (the opt-in expert-major body, the per-pick decode, the bisect alternates).
static bool q4e_dr_host_only() {
    static const bool v = [] {
        const char* g = std::getenv("IE_Q4E_DECODE_GROUPED");
        return std::getenv("IE_Q4E_MOE_EXPMAJOR") || std::getenv("IE_Q4E_SV_NO_G1") || std::getenv("IE_Q4E_SV_NO_G2") ||
               std::getenv("IE_Q4E_SV_NO_RED") || (g && g[0] == '0');
    }();
    return v;
}

// The HC mixing matrices read as the file's Q8_0 blocks at the decode / verify shapes (2026-11-08): qwen4_hc_mix_v2's 8-bit
// down / up instead of the F16 copies the loader dequantizes to -- about half the bytes of the 97 mixes a step, and the
// file's own values (the F16 copy rounds every q * d to 11 bits; ie-qwen4-hc-test: max error vs fp64 4.8e-4 vs 1.8e-3).
// Only when the tensor is Q8_0 on disk (Unsloth's and the converter's files). IE_Q4E_HC_Q8=0 = the F16 copies.
// PLE's flat width (2026-11-08): kPleStreams streams of the model's hidden (Flash-Next 4 x 2560 = q4e_ple_si(cfg_)). The n-gram
// embedding E stays kPleD (16 x 160) wide whatever the hidden: the ple_key / ple_value projections' K.
static uint64_t q4e_ple_si(const Qwen4ExpConfig& c) { return uint64_t(kPleStreams) * c.hidden; }
static bool q4e_hc_q8() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_HC_Q8"); return !(e && e[0] == '0'); }();
    return v;
}
inline float bf16_to_fp32(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Dequantize one whole GGUF tensor to fp32, GGUF element order. Returns error
// text on unsupported dtype. Covers every dtype the real UD-Q4_K_XL file uses
// for DEVICE-bound tensors (F32/F16/BF16/Q8_0) plus the K-quants/Q5_1 so a
// differently-quantized qwen4exp GGUF still loads.
std::string dequant_tensor_fp32(const GgufTensorInfo* t, std::vector<float>& out) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) n *= t->shape[d];
    out.resize(n);
    switch (t->dtype) {
        case DType::kF32:
            std::memcpy(out.data(), t->data, n * sizeof(float));
            return {};
        case DType::kF16: {
            const auto* s = reinterpret_cast<const uint16_t*>(t->data);
            for (uint64_t i = 0; i < n; ++i)
                out[i] = float(sycl::bit_cast<sycl::half>(s[i]));
            return {};
        }
        case DType::kBF16: {
            const auto* s = reinterpret_cast<const uint16_t*>(t->data);
            for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(s[i]);
            return {};
        }
        case DType::kQ8_0:  ref::dequant_q8_0_buffer(t->data, n, out.data()); return {};
        case DType::kQ4_K:  ref::dequant_q4_K_buffer(t->data, n, out.data()); return {};
        case DType::kQ5_K:  ref::dequant_q5_K_buffer(t->data, n, out.data()); return {};
        case DType::kQ6_K:  ref::dequant_q6_K_buffer(t->data, n, out.data()); return {};
        case DType::kQ5_1:  ref::dequant_q5_1_buffer(t->data, n, out.data()); return {};
        // 2026-11-07 (Qwen 4 readiness): every dtype with a CPU reference loads -- the community mixes carry Q5_0 / Q4_0
        // on the 640- / 320- / 160-wide rows K-quants cannot hold, bartowski's Q4_1, and the sub-Q4 types; a file loads
        // (the F16 / int8 fallbacks) rather than refusing on a dtype the kernels do not stream yet.
        case DType::kQ4_0:    ref::dequant_q4_0_buffer(t->data, n, out.data()); return {};
        case DType::kQ4_1:    ref::dequant_q4_1_buffer(t->data, n, out.data()); return {};
        case DType::kQ5_0:    ref::dequant_q5_0_buffer(t->data, n, out.data()); return {};
        case DType::kQ2_K:    ref::dequant_q2_K_buffer(t->data, n, out.data()); return {};
        case DType::kQ3_K:    ref::dequant_q3_K_buffer(t->data, n, out.data()); return {};
        case DType::kIQ4_NL:  ref::dequant_iq4_nl_buffer(t->data, n, out.data()); return {};
        case DType::kIQ4_XS:  ref::dequant_iq4_xs_buffer(t->data, n, out.data()); return {};
        case DType::kIQ2_XXS: ref::dequant_iq2_xxs_buffer(t->data, n, out.data()); return {};
        case DType::kIQ3_XXS: ref::dequant_iq3_xxs_buffer(t->data, n, out.data()); return {};
        default:
            return std::string("qwen4exp load: unsupported device-tensor dtype ") +
                   std::string(type_name(t->dtype));
    }
}

}  // namespace

Qwen4ExpModel::~Qwen4ExpModel() { if (pick_trace_) std::fclose(pick_trace_); free_all(); }

// IE_Q4E_EXPERT_PINS: read an IE_Q4E_EXPERT_HIST file ("L total share share counts[E]" a line, '#' comments) and pin the
// IE_Q4E_PIN_FRAC x slots most-used experts of each layer (at most slots - 8, so the LRU and the prefetch ring keep room).
void Qwen4ExpModel::load_expert_pins(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) { std::fprintf(stderr, "[qwen4exp] expert pins: cannot read %s\n", path); return; }
    const uint32_t E = cfg_.n_experts;
    float frac = 0.5f;
    if (const char* fv = std::getenv("IE_Q4E_PIN_FRAC")) frac = std::clamp(float(std::atof(fv)), 0.05f, 0.9f);
    const uint32_t slots = ecache_slots_;
    const uint32_t P = slots > 8 ? std::min<uint32_t>(uint32_t(std::lround(frac * slots)), slots - 8) : 0;
    if (!P) { std::fclose(f); std::fprintf(stderr, "[qwen4exp] expert pins: the cache is too small to pin (%u slots)\n", slots); return; }
    std::vector<uint8_t> pins(uint64_t(cfg_.n_layers) * E, 0);
    std::vector<uint64_t> counts(E);
    std::vector<uint32_t> order(E);
    char* line = nullptr; size_t cap = 0; uint32_t layers = 0;
    while (getline(&line, &cap, f) > 0) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char* cur = line; char* end = nullptr;
        const unsigned long L = std::strtoul(cur, &end, 10); if (end == cur || L >= cfg_.n_layers) continue; cur = end;
        for (int skip = 0; skip < 3; ++skip) { std::strtod(cur, &end); if (end == cur) break; cur = end; }
        uint32_t n = 0;
        for (; n < E; ++n) { const unsigned long long c = std::strtoull(cur, &end, 10); if (end == cur) break; counts[n] = c; cur = end; }
        if (n != E) continue;
        for (uint32_t e = 0; e < E; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + P, order.end(), [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
        for (uint32_t i = 0; i < P; ++i) if (counts[order[i]]) pins[uint64_t(L) * E + order[i]] = 1;
        ++layers;
    }
    std::free(line); std::fclose(f);
    if (!layers) { std::fprintf(stderr, "[qwen4exp] expert pins: no layer rows in %s\n", path); return; }
    expert_pin_.swap(pins);
    std::fprintf(stderr, "[qwen4exp] expert pins: the %u most-used experts a layer (of %u slots, IE_Q4E_PIN_FRAC %.2f) stay resident once "
                         "loaded; %u layers from %s\n", P, slots, frac, layers, path);
}

void Qwen4ExpModel::free_all() {
    if (n_mtp_steps)
        std::fprintf(stderr, "[qwen4exp FWD] MTP head draft steps: %llu, ms each: fusion %.2f + the head's layer %.2f + mixer / lm_head / pick %.2f\n",
                     (unsigned long long)n_mtp_steps, t_mtp_pre * 1e3 / double(n_mtp_steps), t_mtp_layer * 1e3 / double(n_mtp_steps),
                     t_mtp_head * 1e3 / double(n_mtp_steps));
    if (fwd_stats_on_) {   // IE_Q4E_FWD_STATS
        static const char* kn[3] = {"plain", "spec-verify", "lane rows"};
        for (uint32_t k = 0; k < 3; ++k)
            for (uint32_t r = 0; r < 10; ++r) {
                const FwdStat& f = fwd_stat_[k][r];
                if (!f.n) continue;
                std::fprintf(stderr, "[qwen4exp FWD] layers %u-%u %s %s%u row(s): %llu forwards, %.2f ms each, %.1f expert accesses and "
                                     "%.2f misses each (%.1f %% missed), %.2f of them evicting a resident; the host inside the fills' submissions %.2f ms each\n",
                             layer_lo_, layer_hi_, kn[k], r == 9 ? "> " : "", r == 9 ? 8u : r, (unsigned long long)f.n, f.ms / double(f.n),
                             double(f.picks) / double(f.n), double(f.miss) / double(f.n), f.picks ? 100.0 * double(f.miss) / double(f.picks) : 0.0,
                             double(f.evict) / double(f.n), f.fill_ms / double(f.n));
            }
        fwd_stats_on_ = false;
    }
    if (!droute_.empty() && dr_fwd_dev_ + dr_fwd_host_)
        std::fprintf(stderr, "[qwen4exp] device routing: %llu of %llu decode / verify forwards on the device, %llu picks read "
                             "from the pinned bank, decode miss-rate EMA %.4f (IE_Q4E_DEV_ROUTE_MISS)\n",
                     (unsigned long long)dr_fwd_dev_, (unsigned long long)(dr_fwd_dev_ + dr_fwd_host_),
                     (unsigned long long)dr_reads_host_, dr_miss_ema_);
    droute_.clear();
    if (!expert_hist_.empty()) {   // IE_Q4E_EXPERT_HIST: the per-layer pick histogram and its coverage figures
        if (const char* hp = std::getenv("IE_Q4E_EXPERT_HIST"); hp && *hp) {
            if (FILE* f = std::fopen(hp, "w")) {
                const uint32_t E = cfg_.n_experts, S = ecache_slots_ ? std::min(ecache_slots_, E) : E;
                double mean_s = 0.0, mean_q = 0.0; uint32_t nl = 0;
                std::fprintf(f, "# layer total_picks share_on_top_%u_experts(the cache's slots) share_on_top_quarter counts[%u]\n", S, E);
                for (uint32_t L = 0; L < cfg_.n_layers; ++L) {
                    const uint64_t* h = expert_hist_.data() + uint64_t(L) * E;
                    std::vector<uint64_t> srt(h, h + E);
                    uint64_t tot = 0; for (uint64_t v : srt) tot += v;
                    if (!tot) continue;
                    std::sort(srt.begin(), srt.end(), [](uint64_t x, uint64_t y) { return x > y; });
                    uint64_t a = 0, b = 0;
                    for (uint32_t i = 0; i < E; ++i) { if (i < S) a += srt[i]; if (i < E / 4) b += srt[i]; }
                    std::fprintf(f, "%u %llu %.4f %.4f", L, (unsigned long long)tot, double(a) / double(tot), double(b) / double(tot));
                    for (uint32_t e = 0; e < E; ++e) std::fprintf(f, " %llu", (unsigned long long)h[e]);
                    std::fprintf(f, "\n");
                    mean_s += double(a) / double(tot); mean_q += double(b) / double(tot); ++nl;
                }
                if (nl) std::fprintf(f, "# mean share of picks on the %u most-used experts a layer: %.4f; on the top quarter: %.4f (uniform routing would give %.4f / 0.2500)\n",
                                     S, mean_s / nl, mean_q / nl, double(S) / E);
                std::fclose(f);
                std::fprintf(stderr, "[qwen4exp] expert-usage histogram: %u layers written to %s\n", nl, hp);
            }
        }
        expert_hist_.clear();
    }
    if (ple_prefetch_.joinable()) {   // P4 B49: before anything it reads can go away
        ple_prefetch_stop_.store(true);
        ple_prefetch_.join();
    }
    if (!alloc_) return;
    for (sycl::event& ev : up_ev_) { try { ev.wait(); } catch (...) {} }   // (2026-11-02: no DMA still reads the ring)
    for (uint8_t* p : up_ring_) if (p) { try { sycl::free(p, alloc_->queue()); } catch (...) {} }
    up_ring_.clear(); up_ev_.clear(); up_entry_bytes_ = 0;
    for (void* p : owned_) if (p) alloc_->free(p);
    owned_.clear();
    token_embd_host_.clear(); token_embd_host_.shrink_to_fit();   // (IE_Q4E_HOST_EMBED)
    if (emb_stage_) { alloc_->free_host(emb_stage_); emb_stage_ = nullptr; }
    emb_ev_ = sycl::event{};
    ag_ = AttnGemmScratch{};   // (P4 B49: its buffers were in owned_)
    layers_.clear();
    alloc_ = nullptr;
}

std::string Qwen4ExpModel::load(DeviceAllocator& alloc, const GgufReader& g,
                                const Qwen4ExpConfig& cfg, uint64_t vram_budget_bytes,
                                uint32_t layer_lo, uint32_t layer_hi) {
    alloc_ = &alloc;
    cfg_   = cfg;
    layers_.assign(cfg.n_layers, {});
    layer_lo_ = std::min(layer_lo, cfg.n_layers);
    layer_hi_ = std::min(layer_hi, cfg.n_layers);
    if (layer_lo_ >= layer_hi_) return "qwen4exp load: empty layer range";
    if (vram_budget_bytes == 0) vram_budget_bytes = 28ull << 30;

    char buf[80];
    auto Tl = [&](uint32_t L, const char* n) -> const GgufTensorInfo* {
        std::snprintf(buf, sizeof(buf), "blk.%u.%s", L, n);
        return g.find_tensor(buf);
    };
    std::string err;

    // ---- pass 1: bind every tensor + project device residency BEFORE any
    // upload, so the VRAM guard fires with zero bytes allocated. -------------
    // Layout classes (see the header comment on Qwen4ExpLayer):
    //  kNative   — GGUF element order as-is (HC mats, token_embd, 1-D vectors)
    //  kTransKN  — transposed to [K, N] row-major for gemv_fp16
    //  kSsmPad64 — qwen35 ssm alpha/beta [K, 64]-padded transpose
    enum class Lay { kNative, kTransKN, kSsmPad64, kConvKMajor, kQ8Soa,
                     kQ8Requant, kQ8SoaHcUp };   // kQ8SoaHcUp: kQ8Soa, then qwen4_hc_q8_interleave_up (the HC up's lanes layout)
    struct Job {
        const GgufTensorInfo* t;
        void**  dst_h;     // exactly one of dst_h / dst_f / dst_q8 is set
        float** dst_f;
        Qwen4ExpLayer::Q8W* dst_q8 = nullptr;
        Lay     lay = Lay::kNative;
    };
    std::vector<Job> jobs;
    uint64_t projected = 0;

    // Q8_0 tensors go SoA-native (no F16 copy); other dtypes fall back to
    // the F16 job so any qwen4exp quant still loads.
    // Q8-SoA residency defaults ON since the 2026-08-27 PPL gate certified
    // the trade (streaming +0.42% / chunked −0.90% vs F16; spec lossless +
    // bvs bit-exact under Q8 — the old 1.4e-2 flag was q8 ACTIVATIONS on a
    // parity stage tol, not corpus quality). IE_Q4E_DENSE_Q8=0 opts out.
    const bool q8_dense = qwen4exp_dense_q8();
    auto want_q8 = [&](const GgufTensorInfo* t, const char* name,
                       Qwen4ExpLayer::Q8W* q8dst, sycl::half** h_fallback,
                       Lay fb_lay) -> bool {
        if (!t) { err = std::string("qwen4exp load: missing tensor ") + name; return false; }
        if (!q8_dense) {
            uint64_t n = 1;
            for (uint32_t d2 = 0; d2 < t->n_dims; ++d2) n *= t->shape[d2];
            projected += n * sizeof(sycl::half);
            placement_.push_back({std::string(t->name), "device", "F16", n * 2});
            jobs.push_back({t, reinterpret_cast<void**>(h_fallback), nullptr, nullptr, fb_lay});
            return true;
        }
        // Q8_0 on disk repacks byte-faithfully; any other dtype REQUANTIZES
        // at load (dequant -> per-32-block Q8_0 -> SoA) so the whole dense
        // set shares the int-dot decode/verify path regardless of the file's
        // per-tensor quant mix (2026-08-27 profile: the F16 remainder was
        // 15 of 73 GPU-ms per verify forward).
        const uint64_t K = t->shape[0], N = t->shape[1];
        // qs + the two scale planes (n-major d for decode, KB-major dt for
        // the oneDNN s8 prefill GEMM).
        const uint64_t bytes = N * K + 2 * N * (K / 32) * 2;
        projected += bytes;
        const bool native = t->dtype == DType::kQ8_0;
        placement_.push_back({std::string(t->name), "device",
                              native ? "Q8soa" : "Q8rq", bytes});
        jobs.push_back({t, nullptr, nullptr, q8dst,
                        native ? Lay::kQ8Soa : Lay::kQ8Requant});
        return true;
    };
    auto want = [&](const GgufTensorInfo* t, const char* name,
                    sycl::half** h, float** f, Lay lay = Lay::kNative) -> bool {
        if (!t) { err = std::string("qwen4exp load: missing tensor ") + name; return false; }
        uint64_t n = 1;
        for (uint32_t d = 0; d < t->n_dims; ++d) n *= t->shape[d];
        if (lay == Lay::kSsmPad64) n = t->shape[0] * 64;   // [K,48] -> [K,64] pad
        const uint64_t bytes = n * (h ? sizeof(sycl::half) : sizeof(float));
        projected += bytes;
        placement_.push_back({std::string(t->name), "device", h ? "F16" : "F32", bytes});
        jobs.push_back({t, reinterpret_cast<void**>(h), f, nullptr, lay});
        return true;
    };
    // The HC down / up matrices' raw Q8_0 blocks beside their F16 copy (q4e_hc_q8): only when the file stores them Q8_0.
    auto want_hc8 = [&](const GgufTensorInfo* t, Qwen4ExpLayer::Q8W* dst, bool up) {
        if (!q4e_hc_q8() || !t || t->dtype != DType::kQ8_0 || t->n_dims != 2 || (t->shape[0] % 32) != 0) return;
        if (up && (t->shape[1] % 16) != 0) return;
        const uint64_t K = t->shape[0], N = t->shape[1];
        const uint64_t bytes = N * K + 2 * N * (K / 32) * 2;
        projected += bytes;
        placement_.push_back({std::string(t->name), "device", "Q8soa", bytes});
        jobs.push_back({t, nullptr, nullptr, dst, up ? Lay::kQ8SoaHcUp : Lay::kQ8Soa});
    };
    // A pair of tensors that llama.cpp's converter may have written merged (qwen4exp_split_merged): the separate ones when
    // the file has them, else two views into the merged one. Absent both ways -> null, and want()'s missing-tensor error.
    auto Tsplit = [&](uint32_t L, const char* merged, const char* a, const char* b, uint64_t n_a,
                      const GgufTensorInfo*& ta, const GgufTensorInfo*& tb) {
        ta = Tl(L, a); tb = Tl(L, b);
        if (ta && tb) return;
        const GgufTensorInfo* m = Tl(L, merged);
        if (!m) return;
        GgufTensorInfo va, vb;
        if (!qwen4exp_split_merged(*m, n_a, va, vb)) return;
        tensor_views_.push_back(va); ta = &tensor_views_.back();
        tensor_views_.push_back(vb); tb = &tensor_views_.back();
    };
    auto host_bank = [&](uint32_t L, const char* n,
                         const GgufTensorInfo** dst) -> bool {
        const GgufTensorInfo* t = Tl(L, n);
        const bool gate = std::string(n) == "ffn_gate_exps.weight", up = std::string(n) == "ffn_up_exps.weight";
        if (!t && (gate || up)) {
            // 2026-11-08: a fused gate/up bank (llama.cpp --fuse-gate-up-exps; [K, 2F, E], each expert's F gate rows then
            // its F up rows -- HF's gate_up_proj order) is taken as two half views; prepare_bank_views splits it per expert
            // into the ordinary gate and up banks while it copies them to pinned host (before 11-08: refused).
            if (const GgufTensorInfo* f = Tl(L, "ffn_gate_up_exps.weight")) {
                if (f->n_dims != 3 || (f->shape[1] % 2) != 0 || (f->nbytes % (f->shape[1] * f->shape[2])) != 0) {
                    err = "qwen4exp load: blk." + std::to_string(L) + ".ffn_gate_up_exps.weight is not a [K, 2F, E] bank";
                    return false;
                }
                GgufTensorInfo h = *f;
                h.shape[1] = f->shape[1] / 2;
                h.nbytes = f->nbytes / 2;
                tensor_views_.push_back(h);
                t = &tensor_views_.back();
                fused_half_[t] = {f, gate ? 0u : 1u};
            }
        }
        if (!t) { err = std::string("qwen4exp load: missing expert bank blk.") +
                        std::to_string(L) + "." + n; return false; }
        *dst = t;
        host_bytes_ += t->nbytes;
        placement_.push_back({std::string(t->name), "host", type_name(t->dtype).data(), t->nbytes});
        return true;
    };

    // Globals by role: head-of-pipe owns the embedding (+ PLE below when it
    // owns the PLE block); tail-of-pipe owns the final merge + lm_head.
    if (layer_lo_ == 0) {
        if (!want(g.find_tensor("token_embd.weight"), "token_embd.weight", &token_embd, nullptr)) return err;
    }
    if (layer_hi_ == cfg.n_layers) {
        if (!want_q8(g.find_tensor("output.weight"), "output.weight", &lmh_q8,
                     &lm_head, Lay::kTransKN)) return err;
        if (!want(g.find_tensor("output_hc_up.weight"), "output_hc_up.weight", &out_hc_up, nullptr)) return err;
        if (!want(g.find_tensor("output_hc_down.weight"), "output_hc_down.weight", &out_hc_down, nullptr)) return err;
        want_hc8(g.find_tensor("output_hc_up.weight"), &out_hc_up_q8, true);
        want_hc8(g.find_tensor("output_hc_down.weight"), &out_hc_down_q8, false);
        if (!want(g.find_tensor("output_hc_norm.weight"), "output_hc_norm.weight", nullptr, &out_hc_norm)) return err;
    }
    bool own_ple = false;
    for (int32_t l : cfg.ple_layers)
        if (uint32_t(l) >= layer_lo_ && uint32_t(l) < layer_hi_) own_ple = true;
    if (cfg.has_ple() && own_ple) {
        ple_table = g.find_tensor("per_layer_token_embd.weight");
        if (!ple_table) return "qwen4exp load: missing per_layer_token_embd.weight";
        // 2026-11-02 (GitHub issue 3): the table's dtype sets the gather's row layout. The converter writes IQ4_NL (90 B
        // a row); community GGUFs (Unsloth Q8_0, UD-Q6_K_XL) carry Q8_0 (170 B). Before this the gather read every
        // table as IQ4_NL: a Q8_0 file loaded and answered garbage. Anything else is refused by name, and a table whose
        // bytes do not match its row count at that layout is refused too (a wrong layout can never read past the end).
        ple_dt = ple_table->dtype;
        if (qwen4_ple_row_bytes(ple_dt) == 0)
            return std::string("qwen4exp load: per_layer_token_embd.weight is ") + std::string(type_name(ple_dt)) +
                   "; this engine reads it as IQ4_NL, Q4_0, Q5_0, Q5_1, Q8_0, F16, BF16 or F32 (the converter's and the "
                   "community tables)";
        if (ple_table->n_dims != 2 || ple_table->shape[0] != kPleHeadDim ||
            ple_table->nbytes != ple_table->shape[1] * uint64_t(qwen4_ple_row_bytes(ple_dt)))
            return "qwen4exp load: per_layer_token_embd.weight has " + std::to_string(ple_table->nbytes) + " bytes, not " +
                   std::to_string(ple_table->shape[1]) + " rows x " + std::to_string(qwen4_ple_row_bytes(ple_dt)) + " (" +
                   std::string(type_name(ple_dt)) + ")";
        host_bytes_ += ple_table->nbytes;
        placement_.push_back({std::string(ple_table->name), "host",
                              type_name(ple_table->dtype).data(), ple_table->nbytes});
        // P4 B49: read the table into the page cache (the header's note). MADV_POPULATE_READ prefaults a range and
        // reads it with the kernel's readahead; 256 MiB steps so that a stop is seen quickly.
        const char* pe = std::getenv("IE_Q4E_PLE_PREFETCH");
        const bool pf_off  = pe && pe[0] == '0';
        const bool pf_wait = pe && std::string(pe) == "wait";
        if (!pf_off && ple_table->data && ple_table->nbytes) {
            const uintptr_t page = 4096;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(ple_table->data) & ~(page - 1);
            const uintptr_t hi = (reinterpret_cast<uintptr_t>(ple_table->data) + ple_table->nbytes + page - 1) & ~(page - 1);
            ple_prefetch_stop_.store(false);
            ple_prefetch_ = std::thread([this, lo, hi] {
                const auto t0 = std::chrono::steady_clock::now();
                constexpr uintptr_t kStep = uintptr_t(256) << 20;
                for (uintptr_t a = lo; a < hi && !ple_prefetch_stop_.load(); a += kStep) {
                    const size_t n = size_t(std::min<uintptr_t>(kStep, hi - a));
#ifdef MADV_POPULATE_READ
                    if (::madvise(reinterpret_cast<void*>(a), n, MADV_POPULATE_READ) == 0) continue;
#endif
                    // no MADV_POPULATE_READ on this kernel: touch a byte a page
                    volatile uint8_t sink = 0;
                    for (uintptr_t b = a; b < a + n; b += 4096) sink = sink + *reinterpret_cast<const volatile uint8_t*>(b);
                    (void)sink;
                }
                if (!ple_prefetch_stop_.load())
                    std::fprintf(stderr, "[qwen4exp] PLE table: %.1f GiB read into RAM in %.1f s (IE_Q4E_PLE_PREFETCH=0 turns "
                                 "this off)\n", double(hi - lo) / double(1ull << 30),
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            });
            if (pf_wait) ple_prefetch_.join();
        }
    }

    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        Qwen4ExpLayer& w = layers_[L];
        // HC — every block.
        // (hc_*_down and hc_*_inject arrive merged as hc_*_down_inject from the current llama.cpp converter)
        const GgufTensorInfo *hc_a_down = nullptr, *hc_a_inj = nullptr, *hc_f_down = nullptr, *hc_f_inj = nullptr;
        Tsplit(L, "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", cfg.hc_low_rank, hc_a_down, hc_a_inj);
        Tsplit(L, "hc_ffn_down_inject.weight",  "hc_ffn_down.weight",  "hc_ffn_inject.weight",  cfg.hc_low_rank, hc_f_down, hc_f_inj);
        if (!want(Tl(L, "hc_attn_up.weight"),   "hc_attn_up",   &w.hc_attn_up,   nullptr)) return err;
        if (!want(hc_a_down, "hc_attn_down", &w.hc_attn_down, nullptr)) return err;
        if (!want(Tl(L, "hc_attn_norm.weight"), "hc_attn_norm", nullptr, &w.hc_attn_norm)) return err;
        if (!want(hc_a_inj, "hc_attn_inject", nullptr, &w.hc_attn_inject)) return err;
        if (!want(Tl(L, "hc_ffn_up.weight"),   "hc_ffn_up",   &w.hc_ffn_up,   nullptr)) return err;
        if (!want(hc_f_down, "hc_ffn_down", &w.hc_ffn_down, nullptr)) return err;
        if (!want(Tl(L, "hc_ffn_norm.weight"), "hc_ffn_norm", nullptr, &w.hc_ffn_norm)) return err;
        if (!want(hc_f_inj, "hc_ffn_inject", nullptr, &w.hc_ffn_inject)) return err;
        want_hc8(Tl(L, "hc_attn_up.weight"), &w.hc_attn_up_q8, true);
        want_hc8(hc_a_down, &w.hc_attn_down_q8, false);
        want_hc8(Tl(L, "hc_ffn_up.weight"), &w.hc_ffn_up_q8, true);
        want_hc8(hc_f_down, &w.hc_ffn_down_q8, false);
        if (cfg.is_dense_ffn()) {
            // Dense FFN (2026-11-08): the block's one SwiGLU MLP (blk.N.ffn_gate / ffn_up / ffn_down) binds into the
            // shared-expert slots -- the same Q8 SoA residency and int-dot / s8-GEMM paths; run_block's dense branch runs
            // it with no gate and no routed experts. No router, no banks, no expert cache.
            if (!want_q8(Tl(L, "ffn_gate.weight"), "ffn_gate", &w.shg_q8, &w.ffn_gate_shexp, Lay::kTransKN)) return err;
            if (!want_q8(Tl(L, "ffn_up.weight"),   "ffn_up",   &w.shu_q8, &w.ffn_up_shexp,   Lay::kTransKN)) return err;
            if (!want_q8(Tl(L, "ffn_down.weight"), "ffn_down", &w.shd_q8, &w.ffn_down_shexp, Lay::kTransKN)) return err;
        } else {
        // MoE device side — every block.
        if (!want(Tl(L, "ffn_gate_inp.weight"), "ffn_gate_inp", &w.ffn_gate_inp, nullptr, Lay::kTransKN)) return err;
        if (!want(Tl(L, "ffn_gate_inp_shexp.weight"), "ffn_gate_inp_shexp", &w.ffn_gate_inp_shexp, nullptr)) return err;
        if (!want_q8(Tl(L, "ffn_gate_shexp.weight"), "ffn_gate_shexp", &w.shg_q8,
                     &w.ffn_gate_shexp, Lay::kTransKN)) return err;
        if (!want_q8(Tl(L, "ffn_up_shexp.weight"),   "ffn_up_shexp",   &w.shu_q8,
                     &w.ffn_up_shexp,   Lay::kTransKN)) return err;
        if (!want_q8(Tl(L, "ffn_down_shexp.weight"), "ffn_down_shexp", &w.shd_q8,
                     &w.ffn_down_shexp, Lay::kTransKN)) return err;
        // Routed banks — host.
        if (!host_bank(L, "ffn_gate_exps.weight", &w.gate_exps)) return err;
        if (!host_bank(L, "ffn_up_exps.weight",   &w.up_exps))   return err;
        if (!host_bank(L, "ffn_down_exps.weight", &w.down_exps)) return err;
        }

        if (cfg.is_full_attn(L)) {
            if (!want_q8(Tl(L, "attn_q.weight"),   "attn_q",      &w.q_q8,
                         &w.attn_q, Lay::kTransKN)) return err;
            if (!want(Tl(L, "attn_k.weight"),      "attn_k",      &w.attn_k,      nullptr, Lay::kTransKN)) return err;
            if (!want(Tl(L, "attn_v.weight"),      "attn_v",      &w.attn_v,      nullptr, Lay::kTransKN)) return err;
            if (!want_q8(Tl(L, "attn_output.weight"), "attn_output", &w.attnout_q8,
                         &w.attn_output, Lay::kTransKN)) return err;
            if (!want(Tl(L, "attn_q_norm.weight"), "attn_q_norm", nullptr, &w.attn_q_norm)) return err;
            if (!want(Tl(L, "attn_k_norm.weight"), "attn_k_norm", nullptr, &w.attn_k_norm)) return err;
            // The QSA indexer only when the file has its keys (2026-11-08): without them the runtime attends densely over
            // every cached token (dense_ok = no limit) -- the exact attention QSA approximates past 2051 tokens. The
            // Qwen4-27B reading (llama.cpp #31072): "QSA kernels present, no QSA weights".
            if (cfg.indexer_top_k) {
                if (!want(Tl(L, "indexer.q_proj.weight"), "indexer.q_proj", &w.idx_q_proj, nullptr, Lay::kTransKN)) return err;
                if (!want(Tl(L, "indexer.k_proj.weight"), "indexer.k_proj", &w.idx_k_proj, nullptr, Lay::kTransKN)) return err;
                if (!want(Tl(L, "indexer.q_norm.weight"), "indexer.q_norm", nullptr, &w.idx_q_norm)) return err;
                if (!want(Tl(L, "indexer.k_norm.weight"), "indexer.k_norm", nullptr, &w.idx_k_norm)) return err;
            }
        } else {
            // (attn_qkv | attn_gate and ssm_beta | ssm_alpha arrive merged from the current llama.cpp converter)
            const GgufTensorInfo *qkv_t = nullptr, *gate_t = nullptr, *beta_t = nullptr, *alpha_t = nullptr;
            Tsplit(L, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight",
                   2ull * cfg.ssm_k_heads * cfg.ssm_state + cfg.ssm_inner, qkv_t, gate_t);
            Tsplit(L, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", cfg.ssm_v_heads, beta_t, alpha_t);
            if (!want_q8(qkv_t, "attn_qkv", &w.qkv_q8, &w.attn_qkv, Lay::kTransKN)) return err;
            if (!want_q8(gate_t, "attn_gate", &w.gate_q8, &w.attn_gate, Lay::kTransKN)) return err;
            if (!want(alpha_t, "ssm_alpha", &w.ssm_alpha, nullptr, Lay::kSsmPad64)) return err;
            if (!want(beta_t,  "ssm_beta",  &w.ssm_beta,  nullptr, Lay::kSsmPad64)) return err;
            if (!want(Tl(L, "ssm_a"),            "ssm_a",     nullptr, &w.ssm_a)) return err;
            if (!want(Tl(L, "ssm_dt.bias"),      "ssm_dt.bias", nullptr, &w.ssm_dt)) return err;
            if (!want(Tl(L, "ssm_conv1d.weight"), "ssm_conv1d", &w.ssm_conv, nullptr)) return err;
            if (!want(Tl(L, "ssm_norm.weight"),  "ssm_norm",  &w.ssm_norm, nullptr)) return err;
            if (!want_q8(Tl(L, "ssm_out.weight"), "ssm_out", &w.out_q8,
                         &w.ssm_out, Lay::kTransKN)) return err;
        }
        if (cfg.is_ple_layer(L)) {
            if (!want(Tl(L, "ple_key.weight"),   "ple_key",   &w.ple_key,   nullptr, Lay::kTransKN)) return err;
            if (!want(Tl(L, "ple_value.weight"), "ple_value", &w.ple_value, nullptr, Lay::kTransKN)) return err;
            if (!want(Tl(L, "ple_conv1d.weight"), "ple_conv1d", nullptr, &w.ple_conv, Lay::kConvKMajor)) return err;
            if (!want(Tl(L, "ple_norm_query.weight"), "ple_norm_query", nullptr, &w.ple_norm_query)) return err;
            if (!want(Tl(L, "ple_norm_key.weight"),   "ple_norm_key",   nullptr, &w.ple_norm_key)) return err;
            if (!want(Tl(L, "ple_norm_conv.weight"),  "ple_norm_conv",  nullptr, &w.ple_norm_conv)) return err;
        }
    }

    // ---- VRAM guard: projected weights only (KV/workspaces come later and
    // small); refuse before the first byte moves. ----------------------------
    if (projected > vram_budget_bytes && std::getenv("IE_ALLOW_OOM") == nullptr) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB > budget %.2f GiB",
                      projected / 1073741824.0, vram_budget_bytes / 1073741824.0);
        return std::string("qwen4exp load: projected device weights ") + buf +
               " (IE_ALLOW_OOM=1 to attempt anyway)";
    }

    // ---- pass 2: dequant + upload. -----------------------------------------
    std::vector<float>      f32;
    std::vector<sycl::half> h16;
    sycl::queue& q = alloc.queue();
    // Shared Q8-SoA upload (kQ8Soa + kQ8Requant): qs + n-major d, plus the
    // KB-major dt plane the oneDNN s8 prefill GEMM needs (see Q8W).
    auto upload_q8 = [&](const std::vector<int8_t>& qs,
                         const std::vector<uint16_t>& dd,
                         uint64_t N, uint32_t bpc,
                         Qwen4ExpLayer::Q8W* dst) -> std::string {
        std::vector<uint16_t> dt(dd.size());
        for (uint64_t nn = 0; nn < N; ++nn)
            for (uint32_t b = 0; b < bpc; ++b)
                dt[uint64_t(b) * N + nn] = dd[nn * bpc + b];
        auto* dqs = static_cast<int8_t*>(alloc.malloc(qs.size()));
        auto* ddd = static_cast<uint16_t*>(alloc.malloc(dd.size() * 2));
        auto* ddt = static_cast<uint16_t*>(alloc.malloc(dt.size() * 2));
        if (!dqs || !ddd || !ddt) return "qwen4exp load: q8 soa alloc failed";
        q.memcpy(dqs, qs.data(), qs.size()).wait();
        q.memcpy(ddd, dd.data(), dd.size() * 2).wait();
        q.memcpy(ddt, dt.data(), dt.size() * 2).wait();
        owned_.push_back(dqs); owned_.push_back(ddd); owned_.push_back(ddt);
        dst->qs = dqs; dst->d = ddd; dst->dt = ddt;
        dev_bytes_ += qs.size() + dd.size() * 2 + dt.size() * 2;
        return {};
    };
    for (const Job& j : jobs) {
        if (j.lay == Lay::kQ8Soa || j.lay == Lay::kQ8SoaHcUp) {
            // COPY of qwen35_split build_split's Q8_0 SoA repack (layout must
            // match gemv_q8_0_soa_q8_*): qs[n*K+b*32+i], d[n*bpc+b].
            const uint32_t K = uint32_t(j.t->shape[0]), N = uint32_t(j.t->shape[1]);
            const uint32_t bpc = K / 32;
            const auto* blocks = reinterpret_cast<const block_q8_0*>(j.t->data);
            std::vector<int8_t>   qs(uint64_t(N) * K);
            std::vector<uint16_t> dd(uint64_t(N) * bpc);
            for (uint64_t nn = 0; nn < N; ++nn)
                for (uint32_t b = 0; b < bpc; ++b) {
                    const block_q8_0& blk = blocks[nn * bpc + b];
                    dd[nn * bpc + b] = *reinterpret_cast<const uint16_t*>(&blk.d);
                    for (int i2 = 0; i2 < 32; ++i2)
                        qs[nn * K + uint64_t(b) * 32 + i2] = blk.qs[i2];
                }
            if (j.lay == Lay::kQ8SoaHcUp) {   // the fast HC up kernel's layout (N rows of K = r); dt is unused for these
                std::vector<int8_t> qi(qs.size());
                std::vector<uint16_t> di(dd.size());
                qwen4_hc_q8_interleave_up(qs.data(), dd.data(), N, K, qi.data(), di.data());
                qs.swap(qi);
                dd.swap(di);
            }
            if (auto e = upload_q8(qs, dd, N, bpc, j.dst_q8); !e.empty()) return e;
            continue;
        }
        if (j.lay == Lay::kQ8Requant) {
            // Requantize-at-load: dequant whatever the file stores, then
            // per-32-block Q8_0 in the same SoA layout as kQ8Soa. The block
            // is quantized against the HALF-rounded d (the value the kernels
            // dequant with), so the stored pair round-trips maximally.
            if (auto e = dequant_tensor_fp32(j.t, f32); !e.empty()) return e;
            const uint32_t K = uint32_t(j.t->shape[0]), N = uint32_t(j.t->shape[1]);
            const uint32_t bpc = K / 32;
            std::vector<int8_t>   qs(uint64_t(N) * K);
            std::vector<uint16_t> dd(uint64_t(N) * bpc);
            for (uint64_t nn = 0; nn < N; ++nn)
                for (uint32_t b = 0; b < bpc; ++b) {
                    const float* xb = f32.data() + nn * K + uint64_t(b) * 32;
                    float amax = 0.f;
                    for (int i2 = 0; i2 < 32; ++i2)
                        amax = std::max(amax, std::abs(xb[i2]));
                    const sycl::half dh(amax / 127.f);
                    const float df = float(dh);
                    const float id = df != 0.f ? 1.f / df : 0.f;
                    dd[nn * bpc + b] = *reinterpret_cast<const uint16_t*>(&dh);
                    for (int i2 = 0; i2 < 32; ++i2) {
                        const float v = std::round(xb[i2] * id);
                        qs[nn * K + uint64_t(b) * 32 + i2] =
                            int8_t(std::max(-127.f, std::min(127.f, v)));
                    }
                }
            if (auto e = upload_q8(qs, dd, N, bpc, j.dst_q8); !e.empty()) return e;
            continue;
        }
        if (auto e = dequant_tensor_fp32(j.t, f32); !e.empty()) return e;
        uint64_t n = f32.size();
        void* d = nullptr;
        if (j.dst_f) {                       // F32 tensor
            if (j.lay == Lay::kConvKMajor && j.t->n_dims == 2) {
                // GGUF [K_conv, C] stores (k, c) at c*K+k; the qwen4_ple conv
                // kernel contract is k-major W[k*C + c] — transpose here.
                const uint64_t Kc = j.t->shape[0], C = j.t->shape[1];
                std::vector<float> tr(n);
                for (uint64_t c2 = 0; c2 < C; ++c2)
                    for (uint64_t k = 0; k < Kc; ++k)
                        tr[k * C + c2] = f32[c2 * Kc + k];
                f32.swap(tr);
            }
            d = alloc.malloc(n * sizeof(float));
            if (!d) return "qwen4exp load: device malloc failed (f32)";
            q.memcpy(d, f32.data(), n * sizeof(float)).wait();
            *j.dst_f = static_cast<float*>(d);
            dev_bytes_ += n * sizeof(float);
        } else if (j.lay == Lay::kSsmPad64) {  // ssm alpha/beta: [N=48,K] -> [K,64]
            const uint64_t K = j.t->shape[0], N = j.t->shape[1];
            h16.assign(K * 64, sycl::half(0.f));
            for (uint64_t nn = 0; nn < N; ++nn)
                for (uint64_t k = 0; k < K; ++k)
                    h16[k * 64 + nn] = sycl::half(f32[nn * K + k]);
            d = alloc.malloc(K * 64 * sizeof(sycl::half));
            if (!d) return "qwen4exp load: device malloc failed (ssm proj)";
            q.memcpy(d, h16.data(), K * 64 * sizeof(sycl::half)).wait();
            *j.dst_h = d;
            dev_bytes_ += K * 64 * sizeof(sycl::half);
        } else if (j.lay == Lay::kTransKN && j.t->n_dims == 2) {
            // gemv_fp16 layout: W[k*N+n] from GGUF's W[n*K+k].
            const uint64_t K = j.t->shape[0], N = j.t->shape[1];
            h16.resize(n);
            for (uint64_t nn = 0; nn < N; ++nn)
                for (uint64_t k = 0; k < K; ++k)
                    h16[k * N + nn] = sycl::half(f32[nn * K + k]);
            d = alloc.malloc(n * sizeof(sycl::half));
            if (!d) return "qwen4exp load: device malloc failed (f16)";
            q.memcpy(d, h16.data(), n * sizeof(sycl::half)).wait();
            *j.dst_h = d;
            dev_bytes_ += n * sizeof(sycl::half);
        } else {                             // kNative F16 (HC mats, embd, 1-D)
            h16.resize(n);
            for (uint64_t i = 0; i < n; ++i) h16[i] = sycl::half(f32[i]);
            d = alloc.malloc(n * sizeof(sycl::half));
            if (!d) return "qwen4exp load: device malloc failed (f16)";
            q.memcpy(d, h16.data(), n * sizeof(sycl::half)).wait();
            *j.dst_h = d;
            dev_bytes_ += n * sizeof(sycl::half);
        }
        owned_.push_back(d);
    }
    return {};
}

}  // namespace ie

// ============================ runtime (v0) =================================
// Correctness-first single-GPU forward. Op chain per docs/qwen4/1*.md:
// wide-residual hyper-connections everywhere (no plain norms), DeltaNet via
// the certified qwen35 kernels (sigmoid output gate), EXACT dense attention
// (== QSA while ctx <= top_k + ratio - 1), softmax-top10 MoE with host-
// streamed expert slices, PLE at its ple.layers block.

namespace ie {

namespace {
// P4 B49 (defined before run_block).
bool q4e_attn_gemm_on();
uint32_t q4e_attn_gemm_maxctx();

// Dense-W8 leaf family: A8 int-dot (default) vs A16 (IE_Q4E_A16=1 — F16
// activation, quality-neutral W8: streaming PPL 6.689 == the F16 baseline;
// the +1% A8 cost is activation quantization). A16 default was tried
// 2026-08-27 and pulled back the same day: its naive leaves cost 8-20
// ms/round and dropped the chat-domain decode to 24 t/s, under the
// certified 30 floor (A8 band 30.1-35.6). Flip the default once the A16
// claw-back (DN-pair dual, occupancy at N=640, vectorized x loads) closes
// the gap. Both families' batched rows are per-row bit-identical to their
// own T=1 leaf, so the sv lossless contract holds under either.
static bool dense_a16() {
    static const bool v = [] {
        const char* e = std::getenv("IE_Q4E_A16");
        return e && e[0] == '1';
    }();
    return v;
}

// The int-dot (A8) variants of the Q5_K / Q6_K gate/up bank kernels (qwen4_bank_gemv_grouped_dual_q8s / _tiles_q8s) at the
// decode / verify / lanes / prefill sites, DEFAULT ON since 2026-11-07 (IE_Q4E_KQ_INTDOT=0 = the A16 kernels). Why: the A16
// Q6_K dual kernel ran ALU-bound at 103 GB/s (12.5 of a 36 ms decode step on the UD-Q6_K_XL), the int-dot ones stream at
// 308-395 GB/s (docs/research/2026-11-07-flashnext-q6-profile.md). Gate on the UD-Q5_K_XL (q5_gate.sh): PPL 5.5004 -> 5.5162
// (+0.3 %, the int8 activation rounding the Q4_K path's decode already carries), spec == greedy either way, one card plain
// 20.3 -> 20.8 tok/s, two cards pp 104 -> 124 and decode 32.3 -> 34.1 tok/s, GPU busy 26.6 ms a step (the Q4 file's 26.8).
static bool q4e_kq_intdot() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_KQ_INTDOT"); return !(e && e[0] == '0'); }();
    return v;
}
// The fused swiglu epilogue on the grouped dual gate/up kernels at the decode / verify / lanes MoE sites (2026-11-08, the
// decode host gap, option 1): one launch and one P x EF f16 round trip fewer a MoE layer, bit-identical to dual + swiglu
// (ie-qwen4-bank-test's device-side checks, the bvs chain). DEFAULT ON; IE_Q4E_FUSED_SWIGLU=0 = the separate kernels.
static bool q4e_fused_swiglu() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_FUSED_SWIGLU"); return !(e && e[0] == '0'); }();
    return v;
}
// The ordered MoE reduce with the shared expert's gated add and the f16 cast in the same launch at the decode / verify /
// lanes sites (2026-11-08, the decode host gap, option 1): sigmoid_scalar_axpy's and cast_f32_to_f16's expressions on the
// same fp32 values, so bit-identical to the three launches (reduce, T x axpy, cast). DEFAULT ON; IE_Q4E_FUSED_REDUCE=0 = the
// separate launches.
static bool q4e_fused_reduce() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_FUSED_REDUCE"); return !(e && e[0] == '0'); }();
    return v;
}
// The shared expert's int-dot path at the decode / verify / lanes sites (2026-11-08, the decode host gap, option 1): gate + up
// through gemv_q8_0_soa_q8_batched_dual_sel (one launch, the single kernel's inner loop per output) and swiglu + the h
// quantization through swiglu_quant_q8_1 (one launch, swiglu's f16 value then quantize_q8_1's block math): four launches a
// layer instead of six, bit-identical. DEFAULT ON; IE_Q4E_FUSED_SHEXP=0 = the six launches.
static bool q4e_fused_shexp() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_FUSED_SHEXP"); return !(e && e[0] == '0'); }();
    return v;
}
// The HC combine with the following mix's norm in one launch at the decode / verify shapes (T <= 16; 2026-11-08, the decode
// host gap): the attention-block combine writes the ffn mix's normed state, the ffn-block combine the NEXT block's attention
// mix's (same card, not a PLE block, no capture), bit-identical (ie-qwen4-hc-test). DEFAULT ON; IE_Q4E_HC_CNORM=0 = separate.
static bool q4e_hc_cnorm() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_HC_CNORM"); return !(e && e[0] == '0'); }();
    return v;
}
// The routing-independent work of a MoE layer (the shared expert, its scalar gate, the MoE activation quantization) queued
// behind the router D2H copy BEFORE the host waits for it (2026-11-08, the decode host gap): the GPU runs it during the
// host's routing bubble. A submission reorder only, no numeric change. DEFAULT ON; IE_Q4E_HOIST_SHEXP=0 waits first.
// IE_Q4E_HITS_FIRST (2026-11-10): the routed jobs of cached experts launch before the barrier behind the miss fills (the
// decode / verify MoE body's note). A submission reorder only, no numeric change. DEFAULT ON; =0: every job behind the fills.
static bool q4e_hits_first() {
    static const bool on = [] { const char* v = std::getenv("IE_Q4E_HITS_FIRST"); return !(v && *v == '0'); }();
    return on;
}
// IE_Q4E_KCOPY (2026-11-10): the MoE body's two small copies a layer -- the router logits to the host and the job table to
// the device -- as kernels on the compute queue reading / writing the pinned host buffers, not queue memcpys. A memcpy
// between pinned host memory and the device runs on the card's COPY engine, and the step's kernels then wait for the
// compute -> copy -> compute hand-offs, twice a layer (allocator.cpp's d2h note measured the same on the 27B lanes).
// The bytes moved are the same; no numeric change. DEFAULT ON; IE_Q4E_KCOPY=0 = the queue memcpys.
static int q4e_kcopy() {   // bit 0 = the router logits to the host, bit 1 = the job table to the device
    static const int on = [] { const char* v = std::getenv("IE_Q4E_KCOPY"); return v ? std::atoi(v) : 0; }();
    return on;
}
class ie_q4e_kcopy_u16;
class ie_q4e_kcopy_u32;
static sycl::event q4e_copy_u16(sycl::queue& q, void* dst, const void* src, uint64_t n) {   // n 16-bit words
    if (!(q4e_kcopy() & 1)) return q.memcpy(dst, src, n * 2);
    auto* d = static_cast<uint16_t*>(dst);
    const auto* s = static_cast<const uint16_t*>(src);
    return q.parallel_for<ie_q4e_kcopy_u16>(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = s[i]; });
}
static sycl::event q4e_copy_u32(sycl::queue& q, void* dst, const void* src, uint64_t n) {   // n 32-bit words
    if (!(q4e_kcopy() & 2)) return q.memcpy(dst, src, n * 4);
    auto* d = static_cast<uint32_t*>(dst);
    const auto* s = static_cast<const uint32_t*>(src);
    return q.parallel_for<ie_q4e_kcopy_u32>(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = s[i]; });
}
static bool q4e_hoist_shexp() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_HOIST_SHEXP"); return !(e && e[0] == '0'); }();
    return v;
}
// The QSA attention's key split at the decode / verify shapes (2026-11-08): IE_Q4E_QSA_TILES = tiles a head (16 = the original
// grid: n_q x 16 subgroups, 128 keys each at 2048 selected keys, latency-bound; more tiles = more subgroups and shorter per-tile
// chains). Prefill groups (Tg > 16) keep 16. The cross-tile merge is reassociated by the tile count, the same for verify and
// decode (bvs holds). DEFAULT 64 (2026-11-08): 32 keys a tile at 2048 selected keys, -0.9 ms a step at ctx ~3100, decode PPL 5.7971 -> 5.8039
// on 3072 tokens, the greedy text identical. IE_Q4E_QSA_TILES=16 = the v0.2.36 sums bit for bit. Clamped to [16, 128]; the
// partial scratch holds 128.
static uint32_t q4e_qsa_tiles() {
    static const uint32_t v = [] {
        const char* e = std::getenv("IE_Q4E_QSA_TILES");
        int t = e ? std::atoi(e) : 64;
        if (t < 16) t = 16;
        if (t > 128) t = 128;
        return uint32_t(t);
    }();
    return v;
}
// T=1 attends through the selection (qsa_attend_fused_grp with one row) instead of gathering the selected K / V rows first:
// identical values in identical order, one launch and a 2 x sel_cap x hd copy fewer a QSA layer (2026-11-08).
// IE_Q4E_QSA_FUSED1=0 = gather + split-K as before.
static bool q4e_qsa_fused1() {
    static const bool v = [] { const char* e = std::getenv("IE_Q4E_QSA_FUSED1"); return !(e && e[0] == '0'); }();
    return v;
}
// The int8-DPAS prefill tiles over the K-quant / Q8_0 gate/up banks (qwen4_bank_gemv_grouped_tiles_q8d) at the big-wave
// prefill site (2026-11-07). Q8_0: DEFAULT ON (IE_Q4E_KQ_DPAS_Q8=0 = the A16 tiles) -- bench 64 jobs x 16 rows A16 7.09 ms vs
// DPAS 1.87; on the Unsloth Q8_0 build PPL 5.4590 vs the A16 tiles' 5.4731 and two-card pp 87.4 -> 100.3 tok/s. Q5_K / Q6_K:
// opt-in (IE_Q4E_KQ_DPAS=1), the s-form int-dot tiles are faster there (Q5_K 2.38 vs 2.19 synthetic but pp 148 vs 137 in-model,
// Q6_K 2.47 vs 5.05: its per-16 scales take two dpas a span). Either needs IE_Q4E_KQ_INTDOT on; IE_Q4E_NO_DPAS overrides both.
// The exact-int f16-DPAS DOWN tiles for Q8_0 down banks at both prefill sites (qwen4_bank_gemv_grouped_tiles_down_f16d),
// DEFAULT ON since 2026-11-07 (IE_Q4E_KQ_DPAS_DOWN=0 = the A16 down tiles; IE_Q4E_NO_DPAS / IE_Q4E_NO_DPAS_DOWN override):
// bench 64 jobs x 16 rows A16 3.68 ms -> 1.04; on the Unsloth Q8_0 build PPL 5.4430 vs the A16 tiles' 5.4590 and two-card
// pp 100.4 -> 103.9 tok/s. Every Unsloth build (Q5_K_XL, Q6_K_XL, Q8_0) carries Q8_0 down banks.
static bool q4e_kq_dpas_down(BankQ kind) {
    static const bool off = std::getenv("IE_Q4E_NO_DPAS") != nullptr || std::getenv("IE_Q4E_NO_DPAS_DOWN") != nullptr;
    static const bool on = [] { const char* e = std::getenv("IE_Q4E_KQ_DPAS_DOWN"); return !(e && e[0] == '0'); }();
    return !off && on && qwen4_bank_has_down_f16d(kind);
}
static bool q4e_kq_dpas(BankQ kind) {
    static const bool no_dpas = std::getenv("IE_Q4E_NO_DPAS") != nullptr;
    static const bool kq_dpas_on = [] { const char* e = std::getenv("IE_Q4E_KQ_DPAS"); return e && e[0] == '1'; }();
    static const bool q8_on = [] { const char* e = std::getenv("IE_Q4E_KQ_DPAS_Q8"); return !(e && e[0] == '0'); }();
    if (no_dpas || !q4e_kq_intdot() || !qwen4_bank_has_q8dpas(kind)) return false;
    return kind == BankQ::kQ8_0 ? q8_on : kq_dpas_on;
}

// Opt-out for the T>16 HC-mix gemm path (falls back to mix v2 per-token).
static bool hc_prefill_gemm() {
    static const bool off = std::getenv("IE_Q4E_NO_HC_PREFILL") != nullptr;
    return !off;
}

// COPY of qwen35_split.cpp:extract_cols (copy-not-hoist discipline).
inline sycl::event extract_cols(sycl::queue& q, const sycl::half* src, sycl::half* dst,
                                uint32_t T, uint32_t nh, uint32_t src_stride) {
    return q.parallel_for(sycl::range<1>(uint64_t(T) * nh), [=](sycl::id<1> i) {
        const uint32_t t = uint32_t(i) / nh, h = uint32_t(i) % nh;
        dst[uint64_t(t) * nh + h] = src[uint64_t(t) * src_stride + h];
    });
}

// COPY of qwen3next.cpp:route_from_logits (copy-not-hoist): softmax over all
// E fp32, top-k by prob, renormalize to sum 1, sort ascending by expert id.
void route_from_logits(const float* logit, uint32_t E, uint32_t k,
                       std::vector<std::pair<uint32_t, float>>& out) {
    float m = logit[0];
    for (uint32_t e = 1; e < E; ++e) m = std::max(m, logit[e]);
    double sum = 0.0;
    std::vector<float> prob(E);
    for (uint32_t e = 0; e < E; ++e) { prob[e] = std::exp(logit[e] - m); sum += prob[e]; }
    for (uint32_t e = 0; e < E; ++e) prob[e] = float(prob[e] / sum);
    std::vector<uint32_t> idx(E);
    for (uint32_t e = 0; e < E; ++e) idx[e] = e;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](uint32_t a, uint32_t b) { return prob[a] > prob[b]; });
    float wsum = 0.f;
    for (uint32_t j = 0; j < k; ++j) wsum += prob[idx[j]];
    out.clear();
    for (uint32_t j = 0; j < k; ++j) out.emplace_back(idx[j], prob[idx[j]] / wsum);
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
}

// emb[t, :] = table[ids[t], :]  (F16 rows, GGUF-native token_embd layout).
inline sycl::event gather_embed_rows(sycl::queue& q, const sycl::half* table,
                                     const int32_t* ids, sycl::half* emb,
                                     uint32_t T, uint32_t H) {
    return q.parallel_for(sycl::range<1>(uint64_t(T) * H), [=](sycl::id<1> i) {
        const uint32_t t = uint32_t(i) / H, h = uint32_t(i) % H;
        emb[uint64_t(t) * H + h] = table[uint64_t(ids[t]) * H + h];
    });
}

// acc[i] += w * y[i]   (routed-expert accumulation, fp32 accumulator).
inline sycl::event axpy_f16_to_f32(sycl::queue& q, float* acc, const sycl::half* y,
                                   float w, uint32_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        acc[i] += w * float(y[i]);
    });
}

// acc[i] += sigmoid(s[0]) * y[i]  (always-on shared expert, scalar gate).
inline sycl::event sigmoid_scalar_axpy(sycl::queue& q, float* acc, const sycl::half* y,
                                       const sycl::half* s, uint32_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float sv = float(s[0]);
        acc[i] += (1.f / (1.f + sycl::exp(-sv))) * float(y[i]);
    });
}

inline sycl::event cast_f32_to_f16(sycl::queue& q, const float* x, sycl::half* y,
                                   uint32_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        y[i] = sycl::half(x[i]);
    });
}

// P4 B62 diagnostic: IE_Q4E_DENSE_OK=<positions> keeps exact dense attention up to that context (default: the indexer's
// top_k + 3). Dense attention is O(context) per row: a diagnostic, not a setting.
static uint32_t q4e_dense_ok_override() {
    static const uint32_t v = [] { const char* e = std::getenv("IE_Q4E_DENSE_OK"); return e ? uint32_t(std::max(0, std::atoi(e))) : 0u; }();
    return v;
}

// ---- QSA indexer kernels (spec docs/qwen4/10_qsa_sparse_attention.md) -----

// Pool 4 raw keys (fp32 mean) -> RMS norm (gamma pre-folded) -> partial rope
// (64 of 128, NEOX half-split pairs (r, r+32), theta) at the block's
// FIRST-token position b*4. Order pool -> norm -> rope is the spec's.
inline sycl::event qsa_pool_norm_rope(sycl::queue& q, const sycl::half* raw,
                                      const float* gamma, float* out,
                                      uint32_t b0, uint32_t nb,
                                      float theta, float eps) {
    return q.parallel_for(sycl::range<1>(nb), [=](sycl::id<1> i) {
        const uint32_t b = b0 + uint32_t(i);
        float v[128];
        for (int d = 0; d < 128; ++d) {
            float sm = 0.f;
            for (int j = 0; j < 4; ++j)
                sm += float(raw[(uint64_t(b) * 4 + j) * 128 + d]);
            v[d] = sm * 0.25f;
        }
        float ss = 0.f;
        for (int d = 0; d < 128; ++d) ss += v[d] * v[d];
        const float r = sycl::rsqrt(ss / 128.f + eps);
        for (int d = 0; d < 128; ++d) v[d] = v[d] * r * gamma[d];
        const float pos = float(b * 4);
        for (int rr = 0; rr < 32; ++rr) {
            const float ang = pos * sycl::exp(-2.f * float(rr) / 64.f * sycl::log(theta));
            const float c = sycl::cos(ang), sn = sycl::sin(ang);
            const float a = v[rr], bb = v[rr + 32];
            v[rr]      = a * c - bb * sn;
            v[rr + 32] = a * sn + bb * c;
        }
        float* o = out + uint64_t(b) * 128;
        for (int d = 0; d < 128; ++d) o[d] = v[d];
    });
}

// P4 B62: the same with the block's position taken per frequency from the three M-RoPE streams (pos3 = [3, nb], block
// i's first token; owner(rr) = rr % 3 as rope_imrope3). With an image in the prompt the indexer's QUERY is roped with
// those streams; pooled keys roped at the plain position b * 4 are off by the image's rope delta against it for every
// token after the image. IE_Q4E_QSA_MROPE_KEYS=0 = the plain positions. (Measured 2026-10-05 on a 16.7K-token image
// conversation: four of five replies equal either way, the fifth answered with these keys and ran out of its 420
// tokens thinking without them; not compared against the reference implementation.)
inline sycl::event qsa_pool_norm_rope_m3(sycl::queue& q, const sycl::half* raw,
                                         const float* gamma, float* out,
                                         uint32_t b0, uint32_t nb, const int32_t* pos3,
                                         float theta, float eps) {
    return q.parallel_for(sycl::range<1>(nb), [=](sycl::id<1> i) {
        const uint32_t b = b0 + uint32_t(i);
        float v[128];
        for (int d = 0; d < 128; ++d) {
            float sm = 0.f;
            for (int j = 0; j < 4; ++j)
                sm += float(raw[(uint64_t(b) * 4 + j) * 128 + d]);
            v[d] = sm * 0.25f;
        }
        float ss = 0.f;
        for (int d = 0; d < 128; ++d) ss += v[d] * v[d];
        const float r = sycl::rsqrt(ss / 128.f + eps);
        for (int d = 0; d < 128; ++d) v[d] = v[d] * r * gamma[d];
        for (int rr = 0; rr < 32; ++rr) {
            const float pos = float(pos3[size_t(rr % 3) * nb + size_t(i)]);
            const float ang = pos * sycl::exp(-2.f * float(rr) / 64.f * sycl::log(theta));
            const float c = sycl::cos(ang), sn = sycl::sin(ang);
            const float a = v[rr], bb = v[rr + 32];
            v[rr]      = a * c - bb * sn;
            v[rr + 32] = a * sn + bb * c;
        }
        float* o = out + uint64_t(b) * 128;
        for (int d = 0; d < 128; ++d) o[d] = v[d];
    });
}

// scores[b] = sum_h ReLU(q_h . pk_b), fp32. The 1/sqrt(128) is dropped —
// monotonic, rank-invariant (the llama.cpp PR does the same).
inline sycl::event qsa_score(sycl::queue& q, const sycl::half* qh,
                             const float* pk, float* scores, uint32_t nb) {
    return q.parallel_for(sycl::range<1>(nb), [=](sycl::id<1> i) {
        const float* k = pk + uint64_t(i) * 128;
        float s = 0.f;
        for (int h = 0; h < 4; ++h) {
            float d = 0.f;
            for (int j = 0; j < 128; ++j) d += float(qh[h * 128 + j]) * k[j];
            s += sycl::fmax(d, 0.f);
        }
        scores[i] = s;
    });
}

// Chunk-batched QSA selection (2026-08-27): the per-token loop submitted
// score+topk+expand per token (3 x T launches/layer; a 1024-chunk past
// dense_ok paid ~61K submits/chunk across the 12 full-attn layers). These
// run the SAME per-token math over the whole chunk in ONE launch each —
// outputs bit-identical, pure submit-count change.
inline sycl::event qsa_score_batched(sycl::queue& q, const sycl::half* qh_rows,
                                     uint32_t qh_stride, const float* pk,
                                     float* scores, uint32_t s_stride,
                                     const int32_t* pos, uint32_t nb_max,
                                     uint32_t T) {
    return q.parallel_for(sycl::range<2>(T, nb_max), [=](sycl::id<2> id) {
        const uint32_t t = uint32_t(id[0]), i = uint32_t(id[1]);
        const uint32_t nv = uint32_t(pos[t] + 1) / 4;
        if (i >= nv) return;
        const sycl::half* qh = qh_rows + uint64_t(t) * qh_stride;
        const float* k = pk + uint64_t(i) * 128;
        float s = 0.f;
        for (int h = 0; h < 4; ++h) {
            float d = 0.f;
            for (int j = 0; j < 128; ++j) d += float(qh[h * 128 + j]) * k[j];
            s += sycl::fmax(d, 0.f);
        }
        scores[uint64_t(t) * s_stride + i] = s;
    });
}

inline sycl::event qsa_expand_sel_batched(sycl::queue& q,
                                          const int32_t* blk_sel_rows,
                                          uint32_t bs_stride, uint32_t max_blk,
                                          uint32_t kblk_thresh,
                                          const int32_t* pos,
                                          int32_t* sel_rows, uint32_t sel_stride,
                                          int32_t* n_sel_rows, uint32_t T) {
    return q.parallel_for(sycl::range<1>(T), [=](sycl::id<1> ti) {
        const uint32_t t = uint32_t(ti);
        const int32_t p = pos[t];
        const int32_t n_vis = (p + 1) / 4;
        int32_t* sel_out = sel_rows + uint64_t(t) * sel_stride;
        int32_t n = 0;
        if (uint32_t(n_vis) > kblk_thresh) {
            const int32_t* bs = blk_sel_rows + uint64_t(t) * bs_stride;
            for (uint32_t j = 0; j < max_blk; ++j) {
                const int32_t b = bs[j];
                if (b < 0) continue;
                for (int k = 0; k < 4; ++k) sel_out[n++] = b * 4 + k;
            }
        } else {
            for (int32_t b = 0; b < n_vis; ++b)
                for (int k = 0; k < 4; ++k) sel_out[n++] = b * 4 + k;
        }
        for (int32_t p2 = n_vis * 4; p2 <= p; ++p2) sel_out[n++] = p2;
        n_sel_rows[t] = n;
    });
}

// MTP fusion helpers. pre_fc_norm_hidden is ONE ungrouped RMSNorm over the
// full hc*H (10240) carried vector — vLLM mtp.py builds
// GemmaRMSNorm(hidden_size * hc_count) and flattens before applying;
// SGLang qwen4_exp_mtp.py comments "ONE GemmaRMSNorm over the full 10240".
// The per-2560-branch variant this shipped with is NOT the reference
// function whenever branch magnitudes differ (the chained draft steps,
// where accept k1 measurably broke). Gamma indexes the full width either
// way; fp32 in -> f16 out.
inline sycl::event mtp_group_norm_f16(sycl::queue& q, const float* x,
                                      const float* gamma, sycl::half* y,
                                      uint32_t T, uint32_t H, uint32_t hc,
                                      float eps) {
    constexpr int SG = 16;
    return q.parallel_for(sycl::nd_range<1>(uint64_t(T) * SG, SG),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const uint32_t t   = uint32_t(it.get_group(0));
        const uint32_t lid = uint32_t(it.get_local_id(0));
        auto sg = it.get_sub_group();
        const uint64_t D = uint64_t(hc) * H;
        const float* xr = x + t * D;
        float p = 0.f;
        for (uint64_t i = lid; i < D; i += SG) p += xr[i] * xr[i];
        const float ss = sycl::reduce_over_group(sg, p, sycl::plus<float>());
        const float rs = sycl::rsqrt(ss / float(D) + eps);
        sycl::half* yr = y + t * D;
        for (uint64_t i = lid; i < D; i += SG)
            yr[i] = sycl::half(xr[i] * rs * gamma[i]);
    });
}
// wide[t,s,:] = xh[(t*hc+s),:] + xe[t,:]
inline sycl::event mtp_fuse_add(sycl::queue& q, const sycl::half* xh,
                                const sycl::half* xe, float* wide,
                                uint32_t T, uint32_t H, uint32_t hc) {
    return q.parallel_for(sycl::range<1>(uint64_t(T) * hc * H), [=](sycl::id<1> i) {
        const uint32_t h2 = uint32_t(i % H);
        const uint32_t s  = uint32_t((i / H) % hc);
        const uint32_t t  = uint32_t(i / (uint64_t(H) * hc));
        wide[i] = float(xh[(uint64_t(t) * hc + s) * H + h2]) + float(xe[uint64_t(t) * H + h2]);
    });
}

// Prefill MoE expert-major helpers: gather rows by token index, scatter-
// accumulate weighted expert outputs back to token rows (fp32 accumulator).
inline sycl::event gather_bytes_rows(sycl::queue& q, const uint8_t* src,
                                     uint8_t* dst, const int32_t* idx,
                                     uint32_t n_rows, uint32_t row_bytes) {
    return q.parallel_for(sycl::range<1>(uint64_t(n_rows) * row_bytes),
                          [=](sycl::id<1> i) {
        const uint32_t j = uint32_t(i / row_bytes), b = uint32_t(i % row_bytes);
        dst[uint64_t(j) * row_bytes + b] =
            src[uint64_t(uint32_t(idx[j])) * row_bytes + b];
    });
}
inline sycl::event scatter_axpy_rows(sycl::queue& q, float* acc,
                                     const sycl::half* y, const int32_t* idx,
                                     const float* wgt, uint32_t n_rows, uint32_t H) {
    return q.parallel_for(sycl::range<1>(uint64_t(n_rows) * H), [=](sycl::id<1> i) {
        const uint32_t j = uint32_t(i / H), d = uint32_t(i % H);
        acc[uint64_t(uint32_t(idx[j])) * H + d] += wgt[j] * float(y[uint64_t(j) * H + d]);
    });
}
// acc[t,:] += sigmoid(s[t]) * y[t,:]  (batched shared expert).
inline sycl::event sigmoid_rows_axpy(sycl::queue& q, float* acc, const sycl::half* y,
                                     const sycl::half* sgate, uint32_t T, uint32_t H) {
    return q.parallel_for(sycl::range<1>(uint64_t(T) * H), [=](sycl::id<1> i) {
        const uint32_t t = uint32_t(i / H);
        const float sv = float(sgate[t]);
        acc[i] += (1.f / (1.f + sycl::exp(-sv))) * float(y[i]);
    });
}

// ---- fully-device QSA selection chain (no host round-trips) --------------
// Expand the top-k BLOCK ids (desc order, -1 sentinels) into a token-index
// list: all 4 tokens of each selected block (complete blocks only contain
// tokens <= pos, self included — the reference attends the same set), plus
// the always-visible tail [n_vis*4, pos]. Single tiny serial kernel (the
// list is <= 2052 entries); *n_sel_out is written DEVICE-side so the
// downstream gather/attend need no host sync.
inline sycl::event qsa_expand_sel(sycl::queue& q, const int32_t* blk_sel,
                                  uint32_t max_blk, int32_t pos,
                                  int32_t* sel_out, int32_t* n_sel_out) {
    return q.single_task([=]() {
        int32_t n = 0;
        const int32_t n_vis = (pos + 1) / 4;
        if (blk_sel) {
            for (uint32_t j = 0; j < max_blk; ++j) {
                const int32_t b = blk_sel[j];
                if (b < 0) continue;
                for (int32_t k = 0; k < 4; ++k) sel_out[n++] = b * 4 + k;
            }
        } else {   // no selection needed: every complete block is visible
            for (int32_t b = 0; b < n_vis; ++b)
                for (int32_t k = 0; k < 4; ++k) sel_out[n++] = b * 4 + k;
        }
        for (int32_t p2 = n_vis * 4; p2 <= pos; ++p2) sel_out[n++] = p2;
        *n_sel_out = n;
    });
}

// Gather with a DEVICE-side count (upper-bound launch, guard on *n_sel).
inline sycl::event qsa_gather_n(sycl::queue& q, const sycl::half* kc,
                                const sycl::half* vc, sycl::half* gk,
                                sycl::half* gv, const int32_t* sel,
                                const int32_t* n_sel, uint32_t cap,
                                uint32_t n_kv, uint32_t hd,
                                uint32_t src_ctx, uint32_t dst_ctx) {
    return q.parallel_for(sycl::range<1>(uint64_t(cap) * n_kv * hd),
                          [=](sycl::id<1> i) {
        const uint32_t d = uint32_t(i) % hd;
        const uint32_t j = (uint32_t(i) / hd) % cap;
        const uint32_t h = uint32_t(i) / (uint64_t(hd) * cap);
        if (int32_t(j) >= *n_sel) return;
        gk[(uint64_t(h) * dst_ctx + j) * hd + d] =
            kc[(uint64_t(h) * src_ctx + uint32_t(sel[j])) * hd + d];
        gv[(uint64_t(h) * dst_ctx + j) * hd + d] =
            vc[(uint64_t(h) * src_ctx + uint32_t(sel[j])) * hd + d];
    });
}

// The per-tile online-softmax chain of the QSA attention, shared by the split-K and the fused kernels: keys j0..j1-1 of
// one head in order, row_of(j) = the K / V row of key j; writes the tile's partial row pr = {acc[hd], m, l}. 2026-11-08:
// the query row is held in registers and the next key's K / V rows are loaded before the current key's chain -- the same
// operations in the same order as the original loop (bit-identical); the chain no longer waits on each load. DI = hd / 16
// values a lane is a compile-time constant so the per-lane arrays stay in registers (a runtime trip count sent them to
// private memory: 976 us a call against the original loop's 393). hd 256 and 128 are dispatched; anything else takes the
// original loop.
template <int DI, class RowOf>
inline void qsa_tile_chain_t(const sycl::half* qh, const sycl::half* kbase, const sycl::half* vbase,
                             uint32_t lid, int32_t j0, int32_t j1, RowOf row_of, sycl::sub_group sg, float scale,
                             float* pr) {
    constexpr int SG = 16;
    constexpr uint32_t hd = uint32_t(DI) * SG;
    float qv[DI], acc[DI];
    #pragma unroll
    for (int di = 0; di < DI; ++di) { qv[di] = float(qh[lid + uint32_t(di) * SG]); acc[di] = 0.f; }
    float m = -1e30f, l = 0.f;
    if (j0 < j1) {
        sycl::half kc[DI], vc[DI];
        {
            const sycl::half* kr = kbase + row_of(j0) * hd;
            const sycl::half* vr = vbase + row_of(j0) * hd;
            #pragma unroll
            for (int di = 0; di < DI; ++di) { kc[di] = kr[lid + uint32_t(di) * SG]; vc[di] = vr[lid + uint32_t(di) * SG]; }
        }
        for (int32_t j = j0; j < j1; ++j) {
            sycl::half kn[DI], vn[DI];
            const bool more = j + 1 < j1;
            if (more) {
                const sycl::half* kr = kbase + row_of(j + 1) * hd;
                const sycl::half* vr = vbase + row_of(j + 1) * hd;
                #pragma unroll
                for (int di = 0; di < DI; ++di) { kn[di] = kr[lid + uint32_t(di) * SG]; vn[di] = vr[lid + uint32_t(di) * SG]; }
            }
            float p = 0.f;
            #pragma unroll
            for (int di = 0; di < DI; ++di) p += qv[di] * float(kc[di]);
            const float sc = sycl::reduce_over_group(sg, p, sycl::plus<float>()) * scale;
            const float m2 = sycl::fmax(m, sc);
            const float corr = sycl::exp(m - m2);
            const float w = sycl::exp(sc - m2);
            #pragma unroll
            for (int di = 0; di < DI; ++di) acc[di] = acc[di] * corr + w * float(vc[di]);
            l = l * corr + w;
            m = m2;
            if (more) {
                #pragma unroll
                for (int di = 0; di < DI; ++di) { kc[di] = kn[di]; vc[di] = vn[di]; }
            }
        }
    }
    #pragma unroll
    for (int di = 0; di < DI; ++di) pr[lid + uint32_t(di) * SG] = acc[di];
    if (lid == 0) { pr[hd] = m; pr[hd + 1] = l; }
}

// The original loop (runtime hd): the fallback for a head size other than 256 / 128.
template <class RowOf>
inline void qsa_tile_chain_generic(const sycl::half* qh, const sycl::half* kbase, const sycl::half* vbase, uint32_t hd,
                                   uint32_t lid, int32_t j0, int32_t j1, RowOf row_of, sycl::sub_group sg, float scale,
                                   float* pr) {
    constexpr int SG = 16;
    float m = -1e30f, l = 0.f;
    float acc[16];
    for (int d = 0; d < 16; ++d) acc[d] = 0.f;
    for (int32_t j = j0; j < j1; ++j) {
        const sycl::half* kr = kbase + row_of(j) * hd;
        float p = 0.f;
        for (uint32_t d = lid; d < hd; d += SG) p += float(qh[d]) * float(kr[d]);
        const float sc = sycl::reduce_over_group(sg, p, sycl::plus<float>()) * scale;
        const float m2 = sycl::fmax(m, sc);
        const float corr = sycl::exp(m - m2);
        const float w = sycl::exp(sc - m2);
        const sycl::half* vr = vbase + row_of(j) * hd;
        for (uint32_t d = lid, di = 0; d < hd; d += SG, ++di) acc[di] = acc[di] * corr + w * float(vr[d]);
        l = l * corr + w;
        m = m2;
    }
    for (uint32_t d = lid, di = 0; d < hd; d += SG, ++di) pr[d] = acc[di];
    if (lid == 0) { pr[hd] = m; pr[hd + 1] = l; }
}

template <class RowOf>
inline void qsa_tile_chain(const sycl::half* qh, const sycl::half* kbase, const sycl::half* vbase, uint32_t hd,
                           uint32_t lid, int32_t j0, int32_t j1, RowOf row_of, sycl::sub_group sg, float scale,
                           float* pr) {
    if (hd == 256)      qsa_tile_chain_t<16>(qh, kbase, vbase, lid, j0, j1, row_of, sg, scale, pr);
    else if (hd == 128) qsa_tile_chain_t<8>(qh, kbase, vbase, lid, j0, j1, row_of, sg, scale, pr);
    else                qsa_tile_chain_generic(qh, kbase, vbase, hd, lid, j0, j1, row_of, sg, scale, pr);
}

// The cross-tile merge, one WG of hd lanes per (row, head): lane d owns output d. M = the max of the tile maxima (a group
// max: exact whatever the order), the tile weights exp(m_t - M) once into SLM, then L and the output as the weighted sums
// over the tiles in tile order -- the same products and sums in the same order as the original per-lane loop
// (bit-identical), and flat in the tile count where the original re-read and re-exponentiated per lane.
inline void qsa_tile_merge_wg(sycl::nd_item<1> it, const float* pbase, uint32_t tiles, uint32_t hd, float* wt,
                              sycl::half* out) {
    const uint32_t d = uint32_t(it.get_local_id(0));
    float mt = -1e30f;
    if (d < tiles) mt = pbase[uint64_t(d) * (hd + 2) + hd];
    const float M = sycl::reduce_over_group(it.get_group(), mt, sycl::maximum<float>());
    if (d < tiles) wt[d] = sycl::exp(mt - M);
    sycl::group_barrier(it.get_group());
    float L = 0.f;
    for (uint32_t t2 = 0; t2 < tiles; ++t2) L += wt[t2] * pbase[uint64_t(t2) * (hd + 2) + hd + 1];
    const float inv = L > 0.f ? 1.f / L : 0.f;
    float s2 = 0.f;
    for (uint32_t t2 = 0; t2 < tiles; ++t2) s2 += wt[t2] * pbase[uint64_t(t2) * (hd + 2) + d];
    out[d] = sycl::half(s2 * inv);
}

// Split-K one-query attention over gathered rows: pass 1 computes per
// (head, key-tile) partial online-softmax accumulators (m, l, acc[hd]);
// pass 2 merges tiles per head. Occupancy: n_q*tiles WGs instead of n_q.
// The tile count is q4e_qsa_tiles() (part holds up to 128 a head).
inline sycl::event qsa_attend_splitk(sycl::queue& q, const sycl::half* qrow,
                                     const sycl::half* gk, const sycl::half* gv,
                                     const int32_t* n_sel, sycl::half* out,
                                     float* part /* [n_q, tiles, hd+2] */,
                                     uint32_t n_q, uint32_t n_kv, uint32_t hd,
                                     uint32_t cap) {
    constexpr int SG = 16;
    const uint32_t TILES = q4e_qsa_tiles();
    const float scale = 1.0f / sycl::sqrt(float(hd));
    auto e1 = ie::ps(q, "qsa_att_part", [&](sycl::handler& h2) {
        h2.parallel_for(sycl::nd_range<1>(uint64_t(n_q) * TILES * SG, SG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t g2 = uint32_t(it.get_group(0));
            const uint32_t h = g2 / TILES, tile = g2 % TILES;
            const uint32_t lid = uint32_t(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const uint32_t kvh = h / (n_q / n_kv);
            const sycl::half* qh = qrow + uint64_t(h) * hd;
            const int32_t n = *n_sel;
            const int32_t per = (n + int32_t(TILES) - 1) / int32_t(TILES);
            const int32_t j0 = int32_t(tile) * per;
            const int32_t j1 = sycl::min(n, j0 + per);
            qsa_tile_chain(qh, gk + uint64_t(kvh) * cap * hd, gv + uint64_t(kvh) * cap * hd, hd, lid, j0, j1,
                           [](int32_t j) { return uint64_t(j); }, sg, scale,
                           part + (uint64_t(h) * TILES + tile) * (hd + 2));
        });
    });
    return ie::ps(q, "qsa_att_red", [&](sycl::handler& h2) {
        h2.depends_on({e1});
        sycl::local_accessor<float, 1> wt(sycl::range<1>(128), h2);
        h2.parallel_for(sycl::nd_range<1>(uint64_t(n_q) * hd, hd),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t h = uint32_t(it.get_group(0));
            qsa_tile_merge_wg(it, part + uint64_t(h) * TILES * (hd + 2), TILES, hd,
                              wt.get_multi_ptr<sycl::access::decorated::no>().get(), out + uint64_t(h) * hd);
        });
    });
}

// FUSED gather+attend, token-grouped (2026-08-27): reads the KV cache
// through sel[j] directly (the gather was a pure copy -> identical values,
// identical j order -> bit-identical outputs) and carries a token dimension
// so a group of Tg tokens runs in ONE part+reduce launch pair (the per-token
// gather+attend pair was 2 x T launches/layer in QSA prefill). part scratch
// is per-token within the group: part[(t*n_q + h)*TILES + tile][hd+2].
inline sycl::event qsa_attend_fused_grp(sycl::queue& q, const sycl::half* qrows,
                                        const sycl::half* kc, const sycl::half* vc,
                                        const int32_t* sel_rows, uint32_t sel_stride,
                                        const int32_t* n_sel_rows,
                                        sycl::half* out_rows,
                                        float* part, uint32_t n_q, uint32_t n_kv,
                                        uint32_t hd, uint32_t max_ctx, uint32_t Tg) {
    constexpr int SG = 16;
    const uint32_t TILES = Tg > 16 ? 16u : q4e_qsa_tiles();   // prefill groups keep the original grid
    const float scale = 1.0f / sycl::sqrt(float(hd));
    auto e1 = ie::ps(q, "qsa_att_part", [&](sycl::handler& h2) {
        h2.parallel_for(sycl::nd_range<1>(uint64_t(Tg) * n_q * TILES * SG, SG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t g2 = uint32_t(it.get_group(0));
            const uint32_t t  = g2 / (n_q * TILES);
            const uint32_t rem = g2 % (n_q * TILES);
            const uint32_t h = rem / TILES, tile = rem % TILES;
            const uint32_t lid = uint32_t(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const uint32_t kvh = h / (n_q / n_kv);
            const sycl::half* qh = qrows + uint64_t(t) * n_q * hd + uint64_t(h) * hd;
            const int32_t* sel = sel_rows + uint64_t(t) * sel_stride;
            const int32_t n = n_sel_rows[t];
            const int32_t per = (n + int32_t(TILES) - 1) / int32_t(TILES);
            const int32_t j0 = int32_t(tile) * per;
            const int32_t j1 = sycl::min(n, j0 + per);
            qsa_tile_chain(qh, kc + uint64_t(kvh) * max_ctx * hd, vc + uint64_t(kvh) * max_ctx * hd, hd, lid, j0, j1,
                           [sel](int32_t j) { return uint64_t(uint32_t(sel[j])); }, sg, scale,
                           part + ((uint64_t(t) * n_q + h) * TILES + tile) * (hd + 2));
        });
    });
    return ie::ps(q, "qsa_att_red", [&](sycl::handler& h2) {
        h2.depends_on({e1});
        sycl::local_accessor<float, 1> wt(sycl::range<1>(128), h2);
        h2.parallel_for(sycl::nd_range<1>(uint64_t(Tg) * n_q * hd, hd),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t g2 = uint32_t(it.get_group(0));
            const uint32_t t = g2 / n_q, h = g2 % n_q;
            qsa_tile_merge_wg(it, part + (uint64_t(t) * n_q + h) * TILES * (hd + 2), TILES, hd,
                              wt.get_multi_ptr<sycl::access::decorated::no>().get(),
                              out_rows + uint64_t(t) * n_q * hd + uint64_t(h) * hd);
        });
    });
}

// One-query attention over the gathered rows (length read from device).
// No mask, no append: every gathered position is causally legal by
// construction (self included). One WG of 16 lanes per Q head; online
// softmax in fp32; GQA kv head = h / (n_q / n_kv). Correctness-first shape.
inline sycl::event qsa_attend_1row(sycl::queue& q, const sycl::half* qrow,
                                   const sycl::half* gk, const sycl::half* gv,
                                   const int32_t* n_sel, sycl::half* out,
                                   uint32_t n_q, uint32_t n_kv, uint32_t hd,
                                   uint32_t cap) {
    constexpr int SG = 16;
    const float scale = 1.0f / sycl::sqrt(float(hd));
    return ie::ps(q, "qsa_attend1", [&](sycl::handler& h2) {
        h2.parallel_for(sycl::nd_range<1>(uint64_t(n_q) * SG, SG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const uint32_t h = uint32_t(it.get_group(0));
            const uint32_t lid = uint32_t(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const uint32_t kvh = h / (n_q / n_kv);
            const sycl::half* qh = qrow + uint64_t(h) * hd;
            const int32_t n = *n_sel;
            float m = -1e30f, l = 0.f;
            float acc[16];
            for (int d = 0; d < 16; ++d) acc[d] = 0.f;
            for (int32_t j = 0; j < n; ++j) {
                const sycl::half* kr = gk + (uint64_t(kvh) * cap + j) * hd;
                float p = 0.f;
                for (uint32_t d = lid; d < hd; d += SG)
                    p += float(qh[d]) * float(kr[d]);
                const float sc = sycl::reduce_over_group(sg, p, sycl::plus<float>()) * scale;
                const float m2 = sycl::fmax(m, sc);
                const float corr = sycl::exp(m - m2);
                const float w = sycl::exp(sc - m2);
                const sycl::half* vr = gv + (uint64_t(kvh) * cap + j) * hd;
                for (uint32_t d = lid, di = 0; d < hd; d += SG, ++di)
                    acc[di] = acc[di] * corr + w * float(vr[d]);
                l = l * corr + w;
                m = m2;
            }
            const float inv = l > 0.f ? 1.f / l : 0.f;
            for (uint32_t d = lid, di = 0; d < hd; d += SG, ++di)
                out[uint64_t(h) * hd + d] = sycl::half(acc[di] * inv);
        });
    });
}

// gathered[h, j, :] = cache[h, sel[j], :]  (both [n_kv, ctx, hd] head-major).
inline sycl::event qsa_gather(sycl::queue& q, const sycl::half* kc, const sycl::half* vc,
                              sycl::half* gk, sycl::half* gv, const int32_t* sel,
                              uint32_t n_sel, uint32_t n_kv, uint32_t hd,
                              uint32_t src_ctx, uint32_t dst_ctx) {
    return q.parallel_for(sycl::range<1>(uint64_t(n_sel) * n_kv * hd), [=](sycl::id<1> i) {
        const uint32_t d = uint32_t(i) % hd;
        const uint32_t j = (uint32_t(i) / hd) % n_sel;
        const uint32_t h = uint32_t(i) / (uint64_t(hd) * n_sel);
        gk[(uint64_t(h) * dst_ctx + j) * hd + d] =
            kc[(uint64_t(h) * src_ctx + uint32_t(sel[j])) * hd + d];
        gv[(uint64_t(h) * dst_ctx + j) * hd + d] =
            vc[(uint64_t(h) * src_ctx + uint32_t(sel[j])) * hd + d];
    });
}

}  // namespace

// Pinned (USM-host) pages are unevictable and unswappable: allocating past
// what the box can spare livelocks the whole machine instead of failing
// (2026-08-27 freeze — journald died mid "Under memory pressure").  Refuse a
// pin unless /proc/meminfo says the bytes fit with a 32 GiB headroom.
static bool ram_can_pin(uint64_t nbytes) {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return true;  // no meminfo, no opinion
    uint64_t avail_kb = 0;
    char line[128];
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) break;
    std::fclose(f);
    if (!avail_kb) return true;
    constexpr uint64_t headroom = 32ull << 30;
    return avail_kb * 1024ull > nbytes + headroom;
}

// P4 B61 (2026-10-05): the check above no longer refuses a load. It says once what it saw; the pin is made as asked.
static void ram_pin_warn(uint64_t nbytes) {
    static bool said = false;
    if (said) return;
    said = true;
    std::fprintf(stderr, "[qwen4exp] WARNING: pinning %.1f GiB of expert weights with less than that + 32 GiB reported available in "
                         "system RAM; the load goes on (pinned memory cannot be swapped: if RAM runs out the machine can stall; "
                         "IE_Q4E_NO_PIN_BANKS=1 reads the weights from disk instead)\n", double(nbytes) / 1073741824.0);
}

std::string Qwen4ExpModel::prepare_bank_views() {
    if (cfg_.is_dense_ffn()) return {};   // (2026-11-08: a dense FFN has no expert banks)
    // Bank donor (replicated multi-GPU topologies): reuse another instance's
    // prepared views — pinned host USM is context-scoped, and the fleet's
    // shared sycl::context makes it legal on every card. Avoids double-
    // pinning ~66 GB (the 2026-08-27 freeze class). Donor must cover this
    // instance's layer range and have run its own init_runtime first.
    if (bank_donor_) {
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
            const Qwen4ExpLayer& dl = bank_donor_->layers_[L];
            if (!dl.gate_bv.K && layers_[L].gate_exps)
                return "qwen4exp: bank donor has no views for layer " +
                       std::to_string(L) + " (init donor first)";
            layers_[L].gate_bv = dl.gate_bv;
            layers_[L].up_bv   = dl.up_bv;
            layers_[L].down_bv = dl.down_bv;
        }
        return {};
    }
    // Fast paths stream the raw mmap; anything else pre-dequants to a host
    // F16 [E][K,N]-transposed copy for gemv_fp16 (the 2 Q5_K gate/up banks
    // and 5 Q8_0 down banks on the real UD file).
    auto view = [&](const GgufTensorInfo* t, bool is_down,
                    Qwen4ExpLayer::BankView& bv, bool force_f16 = false) -> std::string {
        const uint32_t K = uint32_t(t->shape[0]), N = uint32_t(t->shape[1]);
        const uint32_t E = uint32_t(t->shape[2]);
        bv.K = K; bv.N = N;
        // 2026-11-07 (Qwen 4 readiness): the Q8_0 / Q5_K / Q6_K / Q5_0 / Q4_0 banks stream raw too, through the A16
        // bank kernels (qwen4_bank.hpp); IE_Q4E_RAW_KQ=0 keeps the F16 copy as before (the A/B switch for the gates).
        static const bool raw_kq = [] { const char* v = std::getenv("IE_Q4E_RAW_KQ"); return !v || v[0] != '0'; }();
        BankQ kq_kind{};
        const bool legacy_fast = (!is_down && t->dtype == DType::kQ4_K) || (is_down && t->dtype == DType::kQ5_1);
        const bool kq_fast = !legacy_fast && raw_kq && qwen4_bank_kind(t->dtype, K, kq_kind);
        const bool fast = !force_f16 && (legacy_fast || kq_fast);
        // a fused gate/up bank's half (host_bank): its rows are split out of the fused tensor below
        const auto fh = fused_half_.find(t);
        const bool fused = fh != fused_half_.end();
        // PINNED host copies by default: q.memcpy from mmap (non-USM) memory
        // takes the driver's slow per-call staging path — measured as the
        // process drowning in enqueueUSMMemcpy submissions (2026-08-27,
        // gdb stack). USM-host sources DMA asynchronously (the deepseek4
        // pinned-arena lesson). +66.5 GB host RAM; IE_Q4E_NO_PIN_BANKS=1
        // reverts to mmap-backed streaming on low-RAM boxes.
        static const bool pin_banks =
            std::getenv("IE_Q4E_NO_PIN_BANKS") == nullptr;
        if (fast) {
            if (pin_banks || fused) {   // (a fused half is always copied: its rows are not contiguous in the file)
                if (!ram_can_pin(t->nbytes))   // P4 B61: a warning, the pin goes on as asked
                    ram_pin_warn(t->nbytes);
                void* pin = sycl::malloc_host(t->nbytes, alloc_->queue());
                if (!pin) return "qwen4exp: bank pin alloc failed";
                if (fused) {
                    // expert e of the fused bank: 2N rows, gate rows [0, N) then up rows [N, 2N)
                    const uint64_t row = t->nbytes / (uint64_t(N) * E);
                    const uint8_t* src = fh->second.first->data + uint64_t(fh->second.second) * N * row;
                    for (uint32_t e = 0; e < E; ++e)
                        std::memcpy(static_cast<uint8_t*>(pin) + uint64_t(e) * N * row, src + uint64_t(e) * 2 * N * row,
                                    uint64_t(N) * row);
                } else {
                    std::memcpy(pin, t->data, t->nbytes);
                }
                owned_.push_back(pin);
                bv.raw = static_cast<const uint8_t*>(pin);
            } else {
                bv.raw = static_cast<const uint8_t*>(t->data);
            }
            bv.dt  = t->dtype;
            bv.kq = kq_fast; bv.kind = kq_kind;
            bv.slice_bytes = t->nbytes / E;
            return {};
        }
        // Universal fallback: dequant whole bank -> F16 [E][K*N] transposed.
        std::vector<float> f32;
        if (fused) {   // the fused bank whole, then this half's N rows of every expert
            std::vector<float> all;
            if (auto e = dequant_tensor_fp32(fh->second.first, all); !e.empty()) return e;
            f32.resize(uint64_t(E) * N * K);
            for (uint32_t e = 0; e < E; ++e)
                std::memcpy(f32.data() + uint64_t(e) * N * K,
                            all.data() + (uint64_t(e) * 2 + fh->second.second) * N * K, uint64_t(N) * K * sizeof(float));
        } else if (auto e = dequant_tensor_fp32(t, f32); !e.empty()) return e;
        sycl::half* dst;
        if (pin_banks) {
            const uint64_t need = uint64_t(E) * K * N * sizeof(sycl::half);
            if (!ram_can_pin(need)) ram_pin_warn(need);   // P4 B61
            dst = static_cast<sycl::half*>(
                sycl::malloc_host(need, alloc_->queue()));
            if (!dst) return "qwen4exp: f16 bank pin alloc failed";
            owned_.push_back(dst);
        } else {
            f16_banks_.emplace_back(uint64_t(E) * K * N);
            dst = f16_banks_.back().data();
        }
        for (uint32_t e = 0; e < E; ++e) {
            const float* src = f32.data() + uint64_t(e) * K * N;   // [N, K] rows
            sycl::half*  d   = dst + uint64_t(e) * K * N;          // [K, N]
            for (uint32_t nn = 0; nn < N; ++nn)
                for (uint32_t k = 0; k < K; ++k)
                    d[uint64_t(k) * N + nn] = sycl::half(src[uint64_t(nn) * K + k]);
        }
        bv.f16 = dst;
        bv.kq  = false;
        bv.dt  = DType::kF16;
        bv.slice_bytes = uint64_t(K) * N * sizeof(sycl::half);
        return {};
    };
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        Qwen4ExpLayer& w = layers_[L];
        // The dual gate/up kernels read both banks as one kind: a layer whose gate and up banks differ in dtype (nothing
        // a converter writes today) takes the F16 copy for both rather than reading one bank's bytes as the other's.
        const bool mixed_pair = w.gate_exps->dtype != w.up_exps->dtype;
        if (mixed_pair)
            std::fprintf(stderr, "[qwen4exp] layer %u: gate bank %s and up bank %s differ; both take the F16 copy\n", L,
                         type_name(w.gate_exps->dtype).data(), type_name(w.up_exps->dtype).data());
        if (auto e = view(w.gate_exps, false, w.gate_bv, mixed_pair); !e.empty()) return e;
        if (auto e = view(w.up_exps,   false, w.up_bv,   mixed_pair); !e.empty()) return e;
        if (auto e = view(w.down_exps, true,  w.down_bv); !e.empty()) return e;
    }
    {   // the init line: which banks stream raw through the new kernels, and which still take the F16 copy
        uint32_t n_kq = 0, n_f16 = 0;
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
            for (const auto* bv : {&layers_[L].gate_bv, &layers_[L].up_bv, &layers_[L].down_bv}) {
                if (bv->kq) ++n_kq;
                else if (!bv->raw) ++n_f16;
            }
        if (n_kq || n_f16)
            std::fprintf(stderr, "[qwen4exp] expert banks: %u stream raw through the Q8_0 / Q5_K / Q6_K / Q5_0 / Q4_0 kernels, "
                         "%u take the host F16 copy (IE_Q4E_RAW_KQ=0 sends all %u to the copy)\n", n_kq, n_f16, n_kq + n_f16);
    }
    return {};
}

// IE_Q4E_HOST_EMBED (the header's note). The device table is read back, so the host rows are the bytes the card held.
std::string Qwen4ExpModel::embed_to_host() {
    static const bool off = [] { const char* v = std::getenv("IE_Q4E_HOST_EMBED"); return v && *v == '0'; }();
    if (off || !token_embd || !token_embd_host_.empty()) return {};
    const uint64_t n = uint64_t(cfg_.vocab) * cfg_.hidden;
    try {
        token_embd_host_.resize(n);
        alloc_->queue().wait();
        alloc_->d2h(token_embd_host_.data(), token_embd, n * sizeof(sycl::half));
    } catch (const std::exception& x) {
        token_embd_host_.clear(); token_embd_host_.shrink_to_fit();
        std::fprintf(stderr, "[qwen4exp] the token embedding stays on the card (%s)\n", x.what());
        return {};
    }
    if (auto it = std::find(owned_.begin(), owned_.end(), static_cast<void*>(token_embd)); it != owned_.end()) owned_.erase(it);
    alloc_->free(token_embd);
    token_embd = nullptr;
    dev_bytes_ = dev_bytes_ > n * sizeof(sycl::half) ? dev_bytes_ - n * sizeof(sycl::half) : 0;
    std::fprintf(stderr, "[qwen4exp] token embedding: %.2f GiB moved from the card to system RAM, rows uploaded as they are read "
                         "(IE_Q4E_HOST_EMBED=0 keeps it on the card)\n", double(n * sizeof(sycl::half)) / 1073741824.0);
    return {};
}

// emb_[t, :] = the embedding row of ids[t]: gathered on the card from token_embd, or on the host and uploaded.
sycl::event Qwen4ExpModel::embed_rows(const int32_t* ids_host, uint32_t T) {
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden;
    if (token_embd) return gather_embed_rows(q, token_embd, d_tokens_, emb_, T, H);   // (d_tokens_ holds the ids)
    emb_ev_.wait();   // the upload that last read the stage (long done: every forward ends in a wait)
    if (!emb_stage_) {
        emb_stage_ = static_cast<sycl::half*>(alloc_->malloc_host(uint64_t(std::max<uint32_t>(max_chunk_, 16u)) * H * sizeof(sycl::half)));
        if (!emb_stage_) throw std::runtime_error("qwen4exp: the embedding stage could not be allocated");
    }
    std::vector<int32_t> back;
    if (!ids_host) {   // the ids are on the card only
        back.resize(T);
        q.memcpy(back.data(), d_tokens_, T * sizeof(int32_t)).wait();
        ids_host = back.data();
    }
    const sycl::half* tab = token_embd_host_.data();
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t id = uint32_t(ids_host[t]) < cfg_.vocab ? uint32_t(ids_host[t]) : 0u;
        std::memcpy(emb_stage_ + uint64_t(t) * H, tab + uint64_t(id) * H, H * sizeof(sycl::half));
    }
    emb_ev_ = q.memcpy(emb_, emb_stage_, uint64_t(T) * H * sizeof(sycl::half));
    return emb_ev_;
}

std::string Qwen4ExpModel::init_runtime(uint32_t max_ctx, uint32_t max_chunk,
                                        uint32_t lanes, uint32_t lane_ctx,
                                         uint32_t vram_share, bool defer_cache) {
    if (!alloc_) return "qwen4exp runtime: load() first";
    // Elastic context (the header's note): `max_ctx` stays the admitted context below (the lanes' cap, the attention
    // GEMM's limit); lane 0's context-strided buffers are made for `cap0` tokens and ctx_reserve grows them.
    ctx_limit_ = 0;
    uint32_t cap0 = max_ctx;
    {
        static const bool off = [] { const char* v = std::getenv("IE_Q4E_ELASTIC_CTX"); return v && *v == '0'; }();
        if (ctx_elastic_ && !off && max_ctx > kElasticInit + kElasticStep) { ctx_limit_ = max_ctx; cap0 = kElasticInit; }
    }
    max_ctx_ = cap0; max_chunk_ = max_chunk;
    if (auto e = embed_to_host(); !e.empty()) return e;   // (before any buffer and the cache's sizing)
    const uint32_t H = cfg_.hidden, MT = max_chunk;
    const uint32_t D = cfg_.hc_count * H;                     // 10240
    const uint32_t SI = cfg_.ssm_inner;                       // 6144
    const uint32_t CC = SI + 2u * cfg_.ssm_k_heads * cfg_.ssm_state;  // 10240

    if (auto e = prepare_bank_views(); !e.empty()) return e;

    full_idx_.assign(cfg_.n_layers, -1);
    lin_idx_.assign(cfg_.n_layers, -1);
    int32_t nf = 0, nl = 0;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (cfg_.is_full_attn(L)) full_idx_[L] = nf++; else lin_idx_[L] = nl++;
    if (nf == 0) nf = 1;   // KvCache/DeltaNetState reject zero layers
    if (nl == 0) nl = 1;

    ctx_nf_ = uint32_t(nf);
    KvCacheConfig kc{uint32_t(nf), cfg_.n_kv_heads, cap0, cfg_.head_dim, false};
    if (auto e = kv_.init(*alloc_, kc); !e.empty()) return e;
    DeltaNetStateConfig dc{uint32_t(nl), cfg_.ssm_v_heads, cfg_.ssm_state,
                           cfg_.ssm_state, CC, cfg_.ssm_conv_kernel};
    if (auto e = dn_.init(*alloc_, dc); !e.empty()) return e;

    auto af = [&](uint64_t n) { void* p = alloc_->malloc(n * 4); owned_.push_back(p); return static_cast<float*>(p); };
    auto ah = [&](uint64_t n) { void* p = alloc_->malloc(n * 2); owned_.push_back(p); return static_cast<sycl::half*>(p); };
    auto ai = [&](uint64_t n) { void* p = alloc_->malloc(n * 4); owned_.push_back(p); return static_cast<int32_t*>(p); };

    d_tokens_ = ai(MT); d_pos_ = ai(MT); d_pos3_ = ai(uint64_t(3) * MT);
    d_rpos_ = ai(kMaxRows);   // (2026-10-23: the rows path's rope positions)
    emb_   = ah(uint64_t(MT) * H);
    wide_  = af(uint64_t(MT) * D);
    wide_bank0_ = wide_;
    xn_ws_ = af(uint64_t(MT) * D);
    lo_ws_ = af(uint64_t(MT) * cfg_.hc_low_rank);
    hc_x16_  = ah(uint64_t(MT) * D);
    hc_lo16_ = ah(uint64_t(MT) * cfg_.hc_low_rank);
    {   // [K, N]-transposed HC-weight copies for the T>16 prefill mix:
        // gemm_fp16 wants B in [K, N]; the [N, K] originals stay for v2's
        // per-token GEMV. In-place NT alternatives were rejected measured:
        // oneDNN nt = bit-nondeterministic (k-slice atomics), the hand nt
        // kernel = 3x slow (uncoalesced B staging re-read per M-block).
        // ~26 MB/layer, before the ecache sizing so the adaptive fit sees it.
        auto& tq = alloc_->queue();
        auto tpose = [&](const sycl::half* src, uint32_t N2, uint32_t K2)
            -> sycl::half* {
            if (!src) return nullptr;
            auto* dst = ah(uint64_t(N2) * K2);
            tq.parallel_for(sycl::range<1>(uint64_t(N2) * K2),
                            [=](sycl::id<1> i) {
                const uint32_t n2 = uint32_t(i / K2), k2 = uint32_t(i % K2);
                dst[uint64_t(k2) * N2 + n2] = src[i];
            });
            return dst;
        };
        const uint32_t r = cfg_.hc_low_rank;
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
            Qwen4ExpLayer& wl = layers_[L];
            wl.hc_attn_down_t = tpose(wl.hc_attn_down, r, D);
            wl.hc_attn_up_t   = tpose(wl.hc_attn_up, D, r);
            wl.hc_ffn_down_t  = tpose(wl.hc_ffn_down, r, D);
            wl.hc_ffn_up_t    = tpose(wl.hc_ffn_up, D, r);
        }
        if (mtp_.loaded) {
            mtp_.lw.hc_attn_down_t = tpose(mtp_.lw.hc_attn_down, r, D);
            mtp_.lw.hc_attn_up_t   = tpose(mtp_.lw.hc_attn_up, D, r);
            mtp_.lw.hc_ffn_down_t  = tpose(mtp_.lw.hc_ffn_down, r, D);
            mtp_.lw.hc_ffn_up_t    = tpose(mtp_.lw.hc_ffn_up, D, r);
        }
        out_hc_down_t = tpose(out_hc_down, r, D);
        out_hc_up_t   = tpose(out_hc_up, D, r);
        tq.wait();
    }
    {   // The 8-bit HC sites (q4e_hc_q8): a site reads its Q8_0 blocks when both its down and up have them.
        hc8_.clear();
        auto add_hc8 = [&](const sycl::half* down, const Qwen4ExpLayer::Q8W& dn, const Qwen4ExpLayer::Q8W& up) {
            if (!down || !dn.qs || !dn.d || !up.qs || !up.d) return;
            Qwen4HcQ8 h8;
            h8.down_q = dn.qs; h8.down_d = dn.d; h8.up_q = up.qs; h8.up_d = up.d;
            h8.up_lanes = true;   // the loader repacked every up (kQ8SoaHcUp)
            hc8_[down] = h8;
        };
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
            const Qwen4ExpLayer& wl = layers_[L];
            add_hc8(wl.hc_attn_down, wl.hc_attn_down_q8, wl.hc_attn_up_q8);
            add_hc8(wl.hc_ffn_down, wl.hc_ffn_down_q8, wl.hc_ffn_up_q8);
        }
        add_hc8(out_hc_down, out_hc_down_q8, out_hc_up_q8);
        if (!hc8_.empty())
            std::fprintf(stderr, "[qwen4exp] HC mixing weights: %zu sites read the file's Q8_0 blocks at decode "
                         "(IE_Q4E_HC_Q8=0 = the F16 copies)\n", hc8_.size());
    }
    mixed_ = ah(uint64_t(MT) * H);
    inj_   = af(uint64_t(MT) * cfg_.hc_count);
    blockout_ = ah(uint64_t(MT) * H);
    dn_qkv_ = ah(uint64_t(MT) * CC); dn_conv_ = ah(uint64_t(MT) * CC);
    dn_qpre_ = af(uint64_t(MT) * 2048); dn_kpre_ = af(uint64_t(MT) * 2048);
    dn_vpre_ = af(uint64_t(MT) * SI);
    dn_qrep_ = af(uint64_t(MT) * SI); dn_krep_ = af(uint64_t(MT) * SI);
    dn_ab64_ = ah(uint64_t(MT) * 128);
    dn_a48_ = ah(uint64_t(MT) * cfg_.ssm_v_heads); dn_b48_ = ah(uint64_t(MT) * cfg_.ssm_v_heads);
    dn_g_ = af(uint64_t(MT) * cfg_.ssm_v_heads); dn_beta_ = af(uint64_t(MT) * cfg_.ssm_v_heads);
    dn_out_ = af(uint64_t(MT) * SI);
    dn_z_ = ah(uint64_t(MT) * SI); dn_gn_ = ah(uint64_t(MT) * SI);
    const uint32_t Nq = cfg_.n_q_heads * cfg_.head_dim;          // 6144
    // The widest dense-matmul input (K) and output (N) of this model (2026-11-08): the activation-quantization buffers
    // were sized ssm_inner wide and the prefill scratch 12288 (Flash-Next's attn_q) -- a Qwen 4 with hidden > ssm_inner,
    // more query heads, a dense FFN, or hc * hidden > 12288 (hidden 5120: the HC prefill's 20480) wrote past them.
    const uint32_t KMAX = std::max({H, SI, Nq, cfg_.shared_expert_ffn, cfg_.expert_ffn, cfg_.dense_ffn});
    const uint32_t NMAX = std::max({12288u, cfg_.hc_count * H, CC, SI, 2u * Nq, H, cfg_.shared_expert_ffn,
                                    cfg_.expert_ffn, cfg_.dense_ffn, cfg_.n_experts});
    const uint64_t DQMAX = std::max({uint64_t(H) * 12288u, uint64_t(H) * 2u * Nq, uint64_t(H) * CC, uint64_t(SI) * H,
                                     uint64_t(Nq) * H, uint64_t(H) * cfg_.shared_expert_ffn, uint64_t(H) * cfg_.dense_ffn});
    qg_ = ah(uint64_t(MT) * Nq * 2);
    aq_ = ah(uint64_t(MT) * Nq); agate_ = ah(uint64_t(MT) * Nq);
    ak_ = ah(uint64_t(MT) * cfg_.n_kv_heads * cfg_.head_dim);
    av_ = ah(uint64_t(MT) * cfg_.n_kv_heads * cfg_.head_dim);
    attn_out_ = ah(uint64_t(MT) * Nq);
    // P4 B49: the matmul attention's scratch (ie/prefill_gemm.hpp). Scores + weights: 32M elements (128 + 64 MB); the
    // masked form is used up to IE_Q4E_ATTN_GEMM_MAXCTX keys (default 65536: its cost grows with the context, the
    // gathering kernel's does not). IE_Q4E_ATTN_GEMM=0 turns both forms off. Counted by the expert cache's budget (the
    // device's free memory is read after this).
    if (nf > 0 && q4e_attn_gemm_on() && onednn_available()) {
        const uint32_t gqa = cfg_.n_q_heads / cfg_.n_kv_heads;
        const uint64_t Tc = (uint64_t(MT) + kAttnGemmRowStep - 1) / kAttnGemmRowStep * kAttnGemmRowStep;
        ag_maxctx_ = std::min<uint32_t>(q4e_attn_gemm_maxctx(), max_ctx);
        const uint32_t keys_max = std::min<uint32_t>((ag_maxctx_ + kAttnGemmKeyStep - 1) / kAttnGemmKeyStep * kAttnGemmKeyStep, max_ctx);
        ag_.sp_elems = std::max<uint64_t>(uint64_t(32) << 20, uint64_t(16) * keys_max);
        ag_.qh = ah(Tc * Nq);
        ag_.s  = af(ag_.sp_elems);
        ag_.p  = ah(ag_.sp_elems);
        ag_.o  = af(Tc * gqa * cfg_.head_dim);
        ag_.l  = af(Tc * gqa);
        ag_.mask_words = (keys_max + 31u) / 32u;
        ag_.mask = static_cast<uint32_t*>(alloc_->malloc(Tc * ag_.mask_words * sizeof(uint32_t)));
        if (ag_.mask) owned_.push_back(ag_.mask);
        if (!ag_.qh || !ag_.s || !ag_.p || !ag_.o || !ag_.l || !ag_.mask) return "qwen4exp runtime: attention scratch alloc failed";
    }
    router_out_ = ah(cfg_.n_experts);
    act_q8_ = alloc_->malloc((KMAX / 32) * sizeof(block_q8_1x)); owned_.push_back(act_q8_);
    moe_g_ = ah(cfg_.expert_ffn); moe_u_ = ah(cfg_.expert_ffn); moe_h_ = ah(cfg_.expert_ffn);
    moe_y_ = ah(H);
    sh_g_ = ah(cfg_.shared_expert_ffn); sh_u_ = ah(cfg_.shared_expert_ffn);
    sh_h_ = ah(cfg_.shared_expert_ffn); sh_y_ = ah(H); sh_s_ = ah(1);
    moe_acc_ = af(H);
    bool own_ple = false;
    for (int32_t l : cfg_.ple_layers)
        if (uint32_t(l) >= layer_lo_ && uint32_t(l) < layer_hi_) own_ple = true;
    // P4 B8 request lanes 1..lanes-1: allocated here, before the expert cache, and taken out of its budget below.
    // 2026-10-23: LAZY by default (IE_Q4E_LAZY_LANES=0 = eager, the P4 B8 load): nothing is allocated here, the cache takes
    // the one-lane budget, and lane_ensure wakes a lane on its first request by giving lane_slots_ slots a layer back
    // (ecache_shrink). The admission rule below is checked for the lanes that will wake.
    uint64_t lanes_total = 0;
    lane_ready_.assign(std::max(1u, lanes), 0);
    lane_ready_[0] = 1;
    lanes_lazy_ = false;
    lane_slots_ = mtp_lane0_slots_ = 0;
    if (lanes > 1) {
        const uint32_t lctx = lane_ctx ? std::min(lane_ctx, max_ctx) : max_ctx;
        Q4eLaneShape sh;
        sh.n_full = uint32_t(nf); sh.n_lin = uint32_t(nl);
        sh.n_kv_heads = cfg_.n_kv_heads; sh.head_dim = cfg_.head_dim;
        sh.idx_head_dim = cfg_.indexer_top_k ? cfg_.indexer_head_dim : 0;
        sh.v_heads = cfg_.ssm_v_heads; sh.state = cfg_.ssm_state;
        sh.conv_channels = CC; sh.conv_kernel = cfg_.ssm_conv_kernel;
        sh.ple_conv_floats = (cfg_.has_ple() && own_ple) ? uint64_t(kPleStateRows) * q4e_ple_si(cfg_) : 0;
        lane_bytes_ = q4e_lane_bytes(sh, lctx);
        lane_lctx_ = lctx; lane_nf_ = uint32_t(nf); lane_nl_ = uint32_t(nl); lane_cc_ = CC; lane_ple_floats_ = sh.ple_conv_floats;
        mtp_lane_bytes_ = mtp_.loaded ? mtp_lane_bytes(lctx) : 0;
        lanes_.resize(lanes);
        for (uint32_t i = 1; i < lanes; ++i) lanes_[i].max_ctx = lctx;
        lanes_lazy_ = [] { const char* v = std::getenv("IE_Q4E_LAZY_LANES"); return !(v && *v == '0'); }();
        if (!lanes_lazy_) {
            lanes_total = (lane_bytes_ + mtp_lane_bytes_) * (lanes - 1);
            for (uint32_t i = 1; i < lanes; ++i) {
                if (auto e = lane_alloc(i); !e.empty()) return e;
                if (mtp_.loaded) if (auto e = mtp_lane_alloc(i); !e.empty()) return e;
                lane_ready_[i] = 1;
            }
        }
    }
    // 2026-10-23: the spec-verify checkpoint slabs before the cache is sized (the lanes' MTP rounds verify on both stages)
    if (want_verify_) if (auto e = vck_alloc(cfg_.has_ple() && own_ple); !e.empty()) return e;
    // 2026-11-02: the cache is sized last (init_ecache); with defer_cache the caller sizes it later, once every stage
    // that shares this card has its context and the tail its draft head (IE_Q4E_LOGICAL_CARDS, the run2 gate)
    ecache_lanes_total_ = lanes_total;
    ecache_deferred_ = defer_cache;
    // (2026-11-10 evening: the cache is sized at the END of this function -- see there)
    if (cfg_.has_ple() && own_ple) {
        e16_ = ah(uint64_t(MT) * kPleD);   // E (16 x 160 wide), whatever the hidden
        ple_key_out_ = ah(uint64_t(MT) * D);
        ple_v_out_   = ah(uint64_t(MT) * H);
        ple_conv_state_ = af(uint64_t(kPleStateRows) * q4e_ple_si(cfg_));
        ple_ws_ = af(qwen4_ple_workspace_floats(MT, cfg_.hidden));
    }
    if (cfg_.indexer_top_k) {
        const uint32_t nf2 = uint32_t(nf);
        qsa_sel_cap_ = cfg_.indexer_top_k + 4;   // 512 blocks x4 + tail(3) + self
        // (elastic context: lane 0's caches at its capacity; the score workspaces at the widest lane's context)
        ws_ctx_ = std::max(cap0, lanes > 1 ? (lane_ctx ? std::min(lane_ctx, max_ctx) : max_ctx) : cap0);
        idx_kcache_ = ah(uint64_t(nf2) * cap0 * cfg_.indexer_head_dim);
        blk_keys_   = af(uint64_t(nf2) * (cap0 / 4) * cfg_.indexer_head_dim);
        idx_q_      = ah(uint64_t(MT) * cfg_.indexer_n_heads * cfg_.indexer_head_dim);
        idx_kraw_   = ah(uint64_t(MT) * cfg_.indexer_head_dim);
        qsa_scores_ = af(ws_ctx_ / 4);
        qsa_sel_    = ai(qsa_sel_cap_);
        qsa_blk_sel_ = ai(cfg_.indexer_top_k / 4);
        qsa_scoresT_  = af(uint64_t(MT) * (ws_ctx_ / 4));
        qsa_blk_selT_ = ai(uint64_t(MT) * (cfg_.indexer_top_k / 4));
        qsa_selT_     = ai(uint64_t(MT) * qsa_sel_cap_);
        qsa_nselT_    = ai(MT);
        qsa_partG_    = af(2048ull * cfg_.n_q_heads * (cfg_.head_dim + 2));   // max(64 rows x 16 tiles, 16 rows x 128 tiles)
        qsa_nsel_    = ai(1);
        qsa_part_    = af(uint64_t(cfg_.n_q_heads) * 128 * (cfg_.head_dim + 2));   // up to 128 tiles (IE_Q4E_QSA_TILES)
        qsa_gk_ = ah(uint64_t(cfg_.n_kv_heads) * qsa_sel_cap_ * cfg_.head_dim);
        qsa_gv_ = ah(uint64_t(cfg_.n_kv_heads) * qsa_sel_cap_ * cfg_.head_dim);
        blk_done_.assign(nf2, 0);
    }
    if (layer_hi_ == cfg_.n_layers) logits_ = ah(cfg_.vocab);
    // P4 B17: a row group's logits (lanes only; ~7.9 MB at vocab 248K, inside the 4 GiB reserve, not in the lane admission)
    if (lanes > 1 && layer_hi_ == cfg_.n_layers) {
        rows_logits_ = ah(uint64_t(kMaxRows) * cfg_.vocab);
        if (!rows_logits_) return "qwen4exp runtime: rows logits alloc failed";
    }
    if (mtp_.loaded) {
        mtp_wide_  = af(uint64_t(MT) * cfg_.hc_count * H);
        mtp_x16_   = ah(uint64_t(MT) * cfg_.hc_count * H);
        mtp_e16_   = ah(uint64_t(MT) * H);
        // 2026-10-23: lane 0's head state (its KV at the whole --ctx) is lazy with lazy lanes: lane_ensure(0) takes it out
        // of the expert cache; one lane (and the eager load) allocates it here as before
        if (!lanes_lazy_) if (auto e = mtp_lane_alloc(0); !e.empty()) return e;
    }
    gemm_c_     = af(uint64_t(MT) * NMAX);
    // T>16 dense-Q8 prefill: dequant-once scratch for the largest dense mat
    // (attn_q [H, 12288]); the batched int-dot would re-read the weight
    // ceil(T/16) times per chunk (the pp 143 -> 123 regression).
    if (qwen4exp_dense_q8()) dq_ws_ = ah(DQMAX);
    router_all_ = ah(uint64_t(MT) * cfg_.n_experts);
    act_q8T_    = alloc_->malloc(uint64_t(MT) * (KMAX / 32) * sizeof(block_q8_1x));
    owned_.push_back(act_q8T_);
    moe_accT_   = af(uint64_t(MT) * H);
    // Mega (pick-major) sizing: the grouped prefill path stages EVERY pick's
    // gate/up/h/down rows at once (MT x n_experts_used rows, one launch per
    // stage per layer) — ~+95 MB device vs the per-expert chunk sizing.
    // (floor: the decode / verify / lanes pick table is 3*16*NU + 16 ints followed by up to 16*NU pick weights)
    const uint64_t PICKS = std::max<uint64_t>(uint64_t(MT) * cfg_.n_experts_used, 64u * cfg_.n_experts_used + 32);
    // (2026-11-08: a dense FFN's gate / up / h rows ride these buffers: MT rows of dense_ffn)
    const uint64_t DFF = uint64_t(MT) * cfg_.dense_ffn;
    moe_gT_ = ah(std::max<uint64_t>(PICKS * cfg_.expert_ffn, DFF));
    moe_uT_ = ah(std::max<uint64_t>(PICKS * cfg_.expert_ffn, DFF));
    // +16 rows of slack: the dpas down kernel's M-group-1 tile loads a full
    // 8 rows past the last job's rows.
    moe_hT_ = ah(std::max<uint64_t>((PICKS + 16) * cfg_.expert_ffn, DFF));
    moe_rsum_ = af((PICKS + 16) * (cfg_.expert_ffn / 32));
    moe_yT_ = ah(PICKS * H);
    moe_tok_idx_ = ai(PICKS);
    moe_tok_w_   = af(PICKS);
    // Worst-case grouped-prefill tiles: every pick row chunked at 16 plus a
    // partial tile per expert (the wave-flush path takes ANY union size, so
    // a fixed cap would overflow once MT * n_experts_used / 16 outgrows it).
    const uint64_t TILES = PICKS / 16 + cfg_.n_experts + 16;
    moe_tiles_   = ai(TILES * 4);
    moe_cells_   = ai(PICKS + MT);
    {
        auto host_alloc = [&](uint64_t bytes) {
            void* p = sycl::malloc_host(bytes, alloc_->queue());
            owned_.push_back(p);
            if (p) std::memset(p, 0, bytes);   // match the zero-init the vectors had
            return p;
        };
        h_tok_idx_ = static_cast<int32_t*>(host_alloc(PICKS * sizeof(int32_t)));
        h_tok_w_   = static_cast<float*>(host_alloc(PICKS * sizeof(float)));
        h_router16_ = static_cast<sycl::half*>(
            host_alloc(uint64_t(16) * cfg_.n_experts * sizeof(sycl::half)));
    }
    h_tiles_.resize(TILES * 4);
    h_cells_.resize(PICKS + MT);
    xg_q8_ = alloc_->malloc(PICKS * (H / 32) * sizeof(block_q8_1x));
    owned_.push_back(xg_q8_);
    act_q8s_  = alloc_->malloc(uint64_t(KMAX / 32) * sizeof(block_q8_1s));
    act_q8sT_ = alloc_->malloc(uint64_t(MT) * (KMAX / 32) * sizeof(block_q8_1s));
    xg_q8s_   = alloc_->malloc(PICKS * (H / 32) * sizeof(block_q8_1s));
    owned_.push_back(act_q8s_); owned_.push_back(act_q8sT_); owned_.push_back(xg_q8s_);
    xg16_  = ah(PICKS * H);
    sgateT_ = ah(MT);
    reset_state();
    for (uint32_t i = 1; i < uint32_t(lanes_.size()); ++i) {   // every extra lane starts as a fresh sequence
        if (!lane_ready(i)) continue;   // (2026-10-23: a lazy lane is made, selected and reset by lane_ensure)
        if (auto e = select_lane(i); !e.empty()) return e;
        reset_state();
    }
    if (auto e = select_lane(0); !e.empty()) return e;
    // 2026-11-10 (evening): the cache is sized HERE, after every buffer above. It used to be sized before the PLE, indexer,
    // logits, head and MoE workspaces, against an estimate of them (1.5 GiB) plus a 4 GiB reserve; at ctx 262000 those
    // buffers really took ~3.3 GiB, so the cards ran with ~2.2 GiB free. With the elastic context the indexer caches and the
    // score workspace are small at the load and the same arithmetic left ~3.8 GiB idle on each card (the owner's question).
    // Now the device's free memory is read with everything allocated and the reserve is the real margin.
    if (!defer_cache) if (auto e = init_ecache(vram_share); !e.empty()) return e;
    return {};
}

// 2026-11-02: the MoE expert cache sized from what the card has left -- init_runtime's last step, or deferred
// (defer_cache) until every stage sharing the card has its context and the tail its draft head, then in chain order with
// vram_share = this stage and the ones still to size on the same card (the loader under IE_Q4E_LOGICAL_CARDS, the run2
// gate on fewer cards than stages). A real N-card box sizes each stage at its init_runtime, as before.
std::string Qwen4ExpModel::init_ecache(uint32_t vram_share) {
    if (!alloc_) return "qwen4exp runtime: load() first";
    if (cfg_.is_dense_ffn()) return {};   // (2026-11-08: a dense FFN has no expert cache)
    if (ecache_slots_) return {};   // sized already
    {   // MoE VRAM expert cache: C slots/layer within IE_Q4E_ECACHE_GB
        // (default 10 GiB). C is derived from the summed per-layer slot sizes.
        uint64_t sum_slot = 0;
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
            sum_slot += layers_[L].gate_bv.slice_bytes +
                        layers_[L].up_bv.slice_bytes +
                        layers_[L].down_bv.slice_bytes;
        // ADAPTIVE default: fill the card to a reserve line (2.5 GiB for
        // driver/display + KV growth + workspaces) instead of a fixed size —
        // per-card budgets then track what load() actually left free
        // (founder 2026-08-27: the cards should be loaded, hit rate is the
        // game). IE_Q4E_ECACHE_GB still overrides.
        const uint64_t gmem =
            alloc_->device().get_info<sycl::info::device::global_mem_size>();
        // 4 GiB reserve: 2.5 proved too thin — the driver near-OOM-migrates
        // and L0 spin-stalls when a tool's real workspaces exceed the 1 GiB
        // estimate (2026-08-27, run2 reference section at ~30/32 GiB).
        // 2026-11-10 (evening): 1 GiB (IE_Q4E_RESERVE_GIB=N.N sets it) plus what the loader says the card takes later
        // (set_late_reserve: the vision tower's encode scratch). While this read 4 GiB the cards really ran with ~2.2 GiB
        // free: the workspaces allocated after the cache was sized took the difference. The cache is sized last now
        // (init_runtime's end), so the reserve is the free memory left on the card. Probed at the owner's launch with 2.5:
        // free stayed 2.25-2.6 GiB through the load, a 33K read, an image, a second lane's wake and a context growth --
        // nothing after the load took more than 0.25 GiB. The cliff (the driver migrating device memory once the card is
        // over-committed: 0.2 tok/s on 2026-10-02) is guarded at every request's start by ecache_ensure_free.
        const uint64_t reserve = [] {
            const char* v = std::getenv("IE_Q4E_RESERVE_GIB");
            const double g = v ? std::atof(v) : 1.0;
            return uint64_t(std::clamp(g, 0.25, 16.0) * 1073741824.0);
        }() + late_reserve_;
        const uint64_t ws_est  = 1536ull << 20;
        const uint64_t used = dev_bytes_ + ws_est;            // weights + ws estimate
        uint64_t budget = gmem > used + reserve ? gmem - used - reserve
                                                : 4ull << 30;
        // 2026-11-02: stages sharing one card (IE_Q4E_LOGICAL_CARDS) split what is free: this stage takes 1/vram_share
        // of it (the first stage on a card half of a two-stage card, the last the rest). 1 on a real N-card box.
        if (vram_share > 1) budget /= vram_share;
        // P4 B46 (2026-10-02): dev_bytes_ counts the WEIGHTS only. The KV cache, the DeltaNet /
        // conv states and the max_chunk_-sized workspaces that init_runtime allocated above were
        // never subtracted, so at --ctx 250000 the budget oversubscribed the card (the owner's
        // Flash-Next load: 32.6 of 32 GiB per card, the driver paging device memory, decode at
        // 0.2 tok/s; capping the cache by hand gave 23.3 tok/s). Ask the device what is really
        // free now -- that figure already excludes everything allocated so far, the lanes' buffers
        // included -- and keep the formula as the ceiling (it still bounds a device that reports
        // more free memory than this process may safely take).
        const sycl::device& dv = alloc_->device();
        if (dv.has(sycl::aspect::ext_intel_free_memory)) {
            const uint64_t free_now = dv.get_info<sycl::ext::intel::info::device::free_memory>();
            // (deferred: init_runtime's workspaces are allocated already, so free_now excludes them -- no ws_est twice)
            const uint64_t ws_left = 0;   // (the workspaces are allocated before the cache in every path now)
            // stages sharing a card keep the reserve once between them: this stage leaves 1/share of it, the last the whole
            const uint64_t reserve_here = vram_share > 1 ? reserve / vram_share : reserve;
            uint64_t from_free = free_now > reserve_here + ws_left ? free_now - reserve_here - ws_left : 0;
            if (vram_share > 1) from_free /= vram_share;
            // the lanes' share is added back here because q4e_lanes_cache_fit below takes it out
            // again (its refusal message needs the pre-lanes budget)
            const uint64_t capped = std::min(budget, from_free + ecache_lanes_total_);
            std::fprintf(stderr,
                "[qwen4exp] expert-cache budget: %.2f GiB from the weights formula, %.2f GiB from the "
                "device's free memory after the context's KV, states and workspaces (%.2f GiB free, "
                "%.1f GiB reserve%s) -> %.2f GiB\n",
                budget / 1073741824.0, (from_free + ecache_lanes_total_) / 1073741824.0,
                free_now / 1073741824.0, reserve / 1073741824.0,
                vram_share > 1 ? (", 1/" + std::to_string(vram_share) + " of the card: stages share it").c_str() : "",
                capped / 1073741824.0);
            budget = capped;
        }
        if (ecache_lanes_total_) {
            // P4 B8: the extra lanes come out of the cache. Refuse, with the numbers, when what is left cannot hold
            // kQ4eLaneMinSlots experts per layer (q4e_lanes_cache_fit, ie/q4e_lanes.hpp).
            uint64_t left = 0;
            const std::string refusal = q4e_lanes_cache_fit(budget, lane_bytes_, uint32_t(lanes_.size() - 1), lanes_[1].max_ctx,
                                                            sum_slot, left);
            std::fprintf(stderr,
                "[qwen4exp] lanes: %zu extra x %.3f GiB at ctx %u -> expert-cache budget %.2f -> %.2f GiB "
                "(%llu -> %llu slots/layer)\n",
                lanes_.size() - 1, lane_bytes_ / 1073741824.0, lanes_[1].max_ctx, budget / 1073741824.0,
                left / 1073741824.0,
                (unsigned long long)std::min<uint64_t>(cfg_.n_experts, budget / sum_slot),
                (unsigned long long)std::min<uint64_t>(cfg_.n_experts, left / sum_slot));
            if (!refusal.empty()) return refusal;
            budget = left;
        }
        sum_slot_ = sum_slot;
        // (elastic context: what lane 0's growth to its limit will take is not the lanes' to count on)
        const uint64_t grow_bytes = ctx_limit_ ? ctx_bytes(ctx_limit_, true) - ctx_bytes(max_ctx_, true) : 0;
        if (lanes_lazy_ && lanes_.size() > 1) {   // 2026-10-23: the lanes that will wake must still leave kQ4eLaneMinSlots
            uint64_t left = 0;
            const std::string refusal = q4e_lanes_cache_fit(budget > grow_bytes ? budget - grow_bytes : 0, lane_bytes_ + mtp_lane_bytes_,
                                                            uint32_t(lanes_.size() - 1), lanes_[1].max_ctx, sum_slot, left);
            if (!refusal.empty()) return refusal;
        }
        if (ctx_limit_)
            std::fprintf(stderr, "[qwen4exp] elastic context: lane 0 holds %u of %u tokens now and grows in the serial turn before a "
                                 "longer prompt is read; %.2f GiB (%u expert slots a layer) stay with the cache until then "
                                 "(IE_Q4E_ELASTIC_CTX=0 = allocated whole)\n", max_ctx_, ctx_limit_, grow_bytes / 1073741824.0,
                         uint32_t(grow_bytes / sum_slot));
        if (const char* e = std::getenv("IE_Q4E_ECACHE_GB"))
            if (int v = std::atoi(e); v > 0) {
                // CLAMP to the adaptive fit: an override above what the card
                // can actually hold oversubscribes VRAM, and sustained
                // eviction pressure wedges the GuC command channel (the
                // 2026-08-27 17:41 desktop crash — IE_Q4E_ECACHE_GB=26 on a
                // 32 GiB card with ~9 GiB resident: TLB-invalidation storms
                // then "Invalid G2H release"). Never trust the env to know
                // the card's headroom.
                const uint64_t want = uint64_t(v) << 30;
                if (want > budget)
                    std::fprintf(stderr,
                        "[qwen4exp] IE_Q4E_ECACHE_GB=%d exceeds the safe fit "
                        "(%.1f GiB free after weights+reserve) — clamped\n",
                        v, budget / 1073741824.0);
                budget = std::min(want, budget);
            }
        ecache_slots_ = uint32_t(std::min<uint64_t>(
            cfg_.n_experts, std::max<uint64_t>(4, budget / sum_slot)));
        // IE_Q4E_ECACHE_SLOTS=N (a TEST switch, 2026-11-10): at most N slots a layer, so a mini model whose experts would all
        // be resident takes the miss paths (the fills, the cached-experts-first order) under the reference check.
        if (const char* e = std::getenv("IE_Q4E_ECACHE_SLOTS"))
            if (const int v = std::atoi(e); v >= 4 && uint32_t(v) < ecache_slots_) {
                std::fprintf(stderr, "[qwen4exp] IE_Q4E_ECACHE_SLOTS=%d: the expert cache capped at %d slots a layer (%u fit) -- a test switch\n",
                             v, v, ecache_slots_);
                ecache_slots_ = uint32_t(v);
            }
        ecache_.resize(cfg_.n_layers);
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
            const Qwen4ExpLayer& w = layers_[L];
            ECache& ec = ecache_[L];
            ec.gate_off = 0;
            ec.up_off   = w.gate_bv.slice_bytes;
            ec.down_off = ec.up_off + w.up_bv.slice_bytes;
            ec.slot_bytes = ec.down_off + w.down_bv.slice_bytes;
            ec.base = alloc_->malloc(uint64_t(ecache_slots_) * ec.slot_bytes);
            if (!ec.base) return "qwen4exp runtime: expert-cache malloc failed";
            owned_.push_back(ec.base);
            ec.slot_of.assign(cfg_.n_experts, -1);
            ec.expert_in.assign(ecache_slots_, -1);
            ec.last_use.assign(ecache_slots_, 0);
            ec.prot.assign(ecache_slots_, 0); ec.n_prot = 0;
        }
        if (const char* hp = std::getenv("IE_Q4E_EXPERT_HIST"); hp && *hp && expert_hist_.empty())
            expert_hist_.assign(uint64_t(cfg_.n_layers) * cfg_.n_experts, 0);
        if (const char* pp = std::getenv("IE_Q4E_EXPERT_PINS"); pp && *pp && expert_pin_.empty()) load_expert_pins(pp);
        std::fprintf(stderr, "[qwen4exp] expert cache: %u slots/layer, %.2f GiB\n",
                     ecache_slots_,
                     double(ecache_slots_) * sum_slot / 1073741824.0);
        if (const char* sv = std::getenv("IE_Q4E_ECACHE_SLRU"); sv && *sv == '1' && !ecache_slru_) {
            ecache_slru_ = true;
            std::fprintf(stderr, "[qwen4exp] IE_Q4E_ECACHE_SLRU=1: the expert cache evicts by segmented LRU (an experiment; host routing "
                                 "only)\n");
        }
        if (const char* fs = std::getenv("IE_Q4E_FWD_STATS"); fs && *fs == '1') fwd_stats_on_ = true;
        if (const char* ps = std::getenv("IE_Q4E_PREFILL_STATS"); ps && *ps == '1') prefill_stats_on_ = true;
        if (const char* tp = std::getenv("IE_Q4E_PICK_TRACE"); tp && *tp && !pick_trace_) {
            const std::string f = std::string(tp) + ".layers" + std::to_string(layer_lo_) + "-" + std::to_string(layer_hi_) + ".u32";
            pick_trace_ = std::fopen(f.c_str(), "wb");
            std::fprintf(stderr, "[qwen4exp] IE_Q4E_PICK_TRACE: expert accesses of layers [%u, %u) -> %s%s\n", layer_lo_, layer_hi_,
                         f.c_str(), pick_trace_ ? "" : " (could not be opened)");
        }
        {   // 2026-11-02: the pinned upload ring (the header note by up_ring_)
            // Measured 2026-11-02 at the owner's launch: the tokens identical, but decode 28.5 / 27.0 / 26.0 -> 24.4 / 21.7 /
            // 20.0 tok/s over three turns (-14..-23 %), the first token 13.6 -> 19.9 s (+47 %), concurrent requests 29-74 %
            // longer, ie-prompt-bench 161 -> 144 tok/s reading: a 9.4 MiB CPU copy per expert miss, and a prefill wave of 48
            // misses blocks on the 32-entry ring. OPT-IN (IE_Q4E_PINNED_UPLOADS=1) for a box whose copy engine faults on the
            // mapping.
            const char* pv = std::getenv("IE_Q4E_PINNED_UPLOADS");
            // 2026-11-10: the copy engine only ever reads pinned memory. With the banks pinned (the default) the direct copies
            // already do; with IE_Q4E_NO_PIN_BANKS=1 (a low-RAM box) they read the pageable file mapping, the case a copy-engine
            // fault (-ENOENT, DEVICE_LOST: GitHub issue 3, known_bugs 46's signature) is reported on -- so that mode stages
            // through the ring unless IE_Q4E_PINNED_UPLOADS=0 says otherwise.
            const bool unpinned_banks = std::getenv("IE_Q4E_NO_PIN_BANKS") != nullptr;
            const bool on = pv ? *pv == '1' : unpinned_banks;
            if (on && !pv)
                std::fprintf(stderr, "[qwen4exp] IE_Q4E_NO_PIN_BANKS: the banks are not pinned, so expert uploads go through the pinned "
                                     "ring (IE_Q4E_PINNED_UPLOADS=0 = straight from the file mapping, as before)\n");
            uint64_t entry = 0;
            for (uint32_t L = layer_lo_; L < layer_hi_; ++L) entry = std::max(entry, ecache_[L].slot_bytes);
            const int rn = [] { const char* v = std::getenv("IE_Q4E_UPLOAD_RING"); const int n = v ? std::atoi(v) : 32;
                                return std::clamp(n, 2, 1024); }();
            for (uint8_t* p : up_ring_) if (p) sycl::free(p, alloc_->queue());
            up_ring_.clear(); up_ev_.clear(); up_next_ = 0; up_entry_bytes_ = 0;
            if (on && entry) {
                up_ring_.assign(size_t(rn), nullptr);
                up_ev_.assign(size_t(rn), sycl::event{});
                bool ok = true;
                for (auto& p : up_ring_) { p = static_cast<uint8_t*>(sycl::malloc_host(entry, alloc_->queue())); ok = ok && p; }
                if (!ok) {
                    for (uint8_t* p : up_ring_) if (p) sycl::free(p, alloc_->queue());
                    up_ring_.clear(); up_ev_.clear();
                    std::fprintf(stderr, "[qwen4exp] expert uploads: the pinned ring could not be allocated; copies straight from the file mapping\n");
                } else {
                    up_entry_bytes_ = entry;
                    std::fprintf(stderr, "[qwen4exp] expert uploads staged through pinned host memory: %d x %.2f MiB ring, one DMA a slot "
                                         "(IE_Q4E_PINNED_UPLOADS=1; measured here: decode 14-23 %% slower and the first token 47 %% later "
                                         "than the copies straight from the mapping)\n",
                                 rn, entry / 1048576.0);
                }
            }
        }
        if (lanes_lazy_ && lanes_.size() > 1) {   // 2026-10-23: what a wake gives back (one slot of slack for the allocator)
            lane_slots_ = uint32_t((lane_bytes_ + mtp_lane_bytes_ + sum_slot - 1) / sum_slot) + 1;
            mtp_lane0_slots_ = mtp_.loaded ? uint32_t((mtp_lane_bytes(max_ctx_) + sum_slot - 1) / sum_slot) + 1 : 0;
            const std::string l0 = mtp_lane0_slots_ ? ", lane 0's head state from " + std::to_string(mtp_lane0_slots_) : std::string();
            std::fprintf(stderr, "[qwen4exp] lazy lanes: %zu extra lane(s) of %.3f GiB at ctx %u wake on their first request, each from "
                                 "%u expert slots a layer%s; the cache once all are awake: %u slots/layer (IE_Q4E_LAZY_LANES=0 = at "
                                 "the load)\n", lanes_.size() - 1, (lane_bytes_ + mtp_lane_bytes_) / 1073741824.0, lanes_[1].max_ctx,
                         lane_slots_, l0.c_str(), ecache_slots_floor());
        }
        copyq_ = std::make_unique<sycl::queue>(
            alloc_->queue().get_context(), alloc_->queue().get_device(),
            sycl::property_list{sycl::property::queue::in_order{}});
        ecache_usable_ = ecache_slots_;
        // ---- P4 B49: VRAM 2 MiB page-alias self-test (glm5next.cpp's, 2026-09-03; IE_Q4E_NO_ALIAS_TEST=1 skips) ----
        // On card 1 two virtual 2 MiB pages of one malloc_device allocation can be backed by ONE physical page: a fill
        // into one expert slot silently rewrites what another slot reads. Found here 2026-10-04 on Flash-Next (ie serve
        // --ctx 65536 --parallel 1, stage B): rows routed through the hit slots came out NaN from the last layers' MoE,
        // their keys / values poisoned the last attention layer's cache, and a later decode step that attended one
        // returned no token (pick -1, finish "stop" after 15 / 61 / 69 tokens). It moves with the allocation layout, so
        // it must be tested, not assumed away. Two passes over ALL of the stage's caches (a page written and read
        // straight back cannot show an alias: its partner is not written yet); every word tagged by a KERNEL (a small
        // probe stays in the caches); word 0 of each page rewritten by the COPY ENGINE and verified by the EUs -- the
        // pair the fills (copyq_) and the kernels use. A page that fails, and the page whose tag it shows, lose their
        // slots: last_use = UINT64_MAX, which no victim scan takes.
        ecache_alias_test();
    }
    return dr_init();
}

// 2026-10-23: the P4 B49 page-alias self-test over this stage's cache buffers (init_runtime, and again after
// ecache_shrink reallocated them: the alias moves with the allocation layout).
void Qwen4ExpModel::ecache_alias_test() {
    if (std::getenv("IE_Q4E_NO_ALIAS_TEST")) return;
    sycl::queue& qq = alloc_->queue();
    constexpr uint64_t PG = 2ull << 20;
    constexpr uint64_t WPP = PG / 8;            // words per 2 MiB page
    constexpr uint64_t kCeMark = 0xFFFFFF;      // word 0's copy-engine tag
    constexpr uint32_t kMaxRep = 64;
    struct Alloc { uint32_t L; uint64_t words, tag0, npages; };
    std::vector<Alloc> als;
    uint64_t tag_base = 1, total_words = 0;
    for (uint32_t L2 = layer_lo_; L2 < layer_hi_; ++L2) {
        const uint64_t nw = uint64_t(ecache_slots_) * ecache_[L2].slot_bytes / 8;
        const uint64_t np = (nw + WPP - 1) / WPP;
        als.push_back({L2, nw, tag_base, np});
        tag_base += np;
        total_words += nw;
    }
    uint32_t* rep  = static_cast<uint32_t*>(alloc_->malloc(4));
    uint64_t* repv = static_cast<uint64_t*>(alloc_->malloc(uint64_t(kMaxRep) * 2 * 8));
    if (rep && repv) {
        const auto at0 = std::chrono::steady_clock::now();
        qq.memset(rep, 0, 4).wait();
        for (const Alloc& a : als) {          // pass 1: tag every word
            uint64_t* p = reinterpret_cast<uint64_t*>(ecache_[a.L].base);
            const uint64_t t0 = a.tag0;
            qq.parallel_for<class Q4eAliasTagK>(sycl::range<1>(a.words), [=](sycl::id<1> id) {
                const uint64_t i = id[0];
                p[i] = ((t0 + i / WPP) << 24) | (i % WPP);
            });
        }
        qq.wait();
        std::vector<uint64_t> ce(tag_base);   // pass 1b: the copy engine rewrites word 0 of every page
        for (const Alloc& a : als) {
            uint8_t* b = static_cast<uint8_t*>(ecache_[a.L].base);
            for (uint64_t k = 0; k < a.npages; ++k) {
                ce[a.tag0 + k - 1] = ((a.tag0 + k) << 24) | kCeMark;
                copyq_->memcpy(b + k * PG, &ce[a.tag0 + k - 1], 8);
            }
        }
        copyq_->wait();
        for (const Alloc& a : als) {          // pass 2: verify with the EUs
            const uint64_t* p = reinterpret_cast<const uint64_t*>(ecache_[a.L].base);
            const uint64_t t0 = a.tag0;
            uint32_t* rp = rep; uint64_t* rv = repv;
            qq.parallel_for<class Q4eAliasChkK>(sycl::range<1>(a.words), [=](sycl::id<1> id) {
                const uint64_t i = id[0];
                const uint64_t w = i % WPP;
                const uint64_t want = ((t0 + i / WPP) << 24) | (w ? w : kCeMark);
                const uint64_t got = p[i];
                if (got == want) return;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> c(*rp);
                const uint32_t k = c.fetch_add(1u);
                if (k < kMaxRep) { rv[2 * k] = t0 + i / WPP; rv[2 * k + 1] = got; }
            });
        }
        qq.wait();
        uint32_t nrep = 0;
        std::vector<uint64_t> hv2(uint64_t(kMaxRep) * 2, 0);
        qq.memcpy(&nrep, rep, 4).wait();
        qq.memcpy(hv2.data(), repv, uint64_t(kMaxRep) * 2 * 8).wait();
        std::vector<std::vector<uint8_t>> bad(cfg_.n_layers);
        for (const Alloc& a : als) bad[a.L].assign(ecache_slots_, 0);
        // a page's slots: the one it starts in and, when it straddles a boundary, the next
        auto mark = [&](uint64_t t, uint32_t& L3, uint64_t& off) {
            for (const Alloc& a : als)
                if (t >= a.tag0 && t < a.tag0 + a.npages) {
                    L3 = a.L; off = (t - a.tag0) * PG;
                    const uint64_t sb = ecache_[a.L].slot_bytes;
                    const uint64_t s0 = off / sb, s1 = (off + PG - 1) / sb;
                    for (uint64_t sl = s0; sl <= s1 && sl < ecache_slots_; ++sl) bad[a.L][sl] = 1;
                    return true;
                }
            return false;
        };
        std::vector<uint64_t> seen;
        for (uint32_t k = 0; k < std::min<uint32_t>(nrep, kMaxRep); ++k) {
            const uint64_t t = hv2[2 * k], got = hv2[2 * k + 1];
            if (std::find(seen.begin(), seen.end(), t) != seen.end()) continue;
            seen.push_back(t);
            uint32_t L3 = 0, L4 = 0; uint64_t off = 0, off4 = 0;
            if (!mark(t, L3, off)) continue;
            if (mark(got >> 24, L4, off4))
                std::fprintf(stderr, "[qwen4exp] VRAM PAGE ALIAS: layer %u cache +%llu reads what was written to layer %u "
                             "cache +%llu -- their slots are quarantined\n", L3, (unsigned long long)off, L4,
                             (unsigned long long)off4);
            else
                std::fprintf(stderr, "[qwen4exp] VRAM PAGE FAULTY: layer %u cache +%llu read back 0x%llx -- its slots are "
                             "quarantined\n", L3, (unsigned long long)off, (unsigned long long)got);
        }
        uint32_t quarantined = 0, worst = 0;
        for (const Alloc& a : als) {
            uint32_t nb = 0;
            for (uint32_t sl = 0; sl < ecache_slots_; ++sl)
                if (bad[a.L][sl]) { ecache_[a.L].last_use[sl] = UINT64_MAX; ++nb; }
            quarantined += nb;
            worst = std::max(worst, nb);
        }
        ecache_usable_ = ecache_slots_ > worst ? ecache_slots_ - worst : 1u;
        std::fprintf(stderr, "[qwen4exp] vram alias test: %.2f GiB in %.2f s, %u bad words, %zu bad pages, %u slots "
                     "quarantined (%u usable a layer)\n", double(total_words) * 8.0 / 1073741824.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - at0).count(),
                     nrep, seen.size(), quarantined, ecache_usable_);
    }
    if (rep) alloc_->free(rep);
    if (repv) alloc_->free(repv);
}

void Qwen4ExpModel::swap_live(LaneState& s) noexcept {
    using std::swap;
    swap(kv_, s.kv);
    swap(dn_, s.dn);
    swap(idx_kcache_, s.idx_kcache);
    swap(blk_keys_, s.blk_keys);
    swap(blk_done_, s.blk_done);
    swap(ple_conv_state_, s.ple_conv_state);
    swap(ple_hist_, s.ple_hist);
    swap(snap_dn_state_, s.snap_dn_state);
    swap(snap_dn_conv_, s.snap_dn_conv);
    swap(snap_ple_conv_, s.snap_ple_conv);
    swap(snap_ple_hist_, s.snap_ple_hist);
    swap(snap_blk_done_, s.snap_blk_done);
    swap(snap_depth_, s.snap_depth);
    swap(vis_spans_, s.vis_spans);
    swap(vis_rows_, s.vis_rows);
    swap(mrope3_, s.mrope3);
    swap(mrope_n_, s.mrope_n);
    swap(mrope_delta_, s.mrope_delta);
    swap(max_ctx_, s.max_ctx);
    // 2026-10-23: the lane's MTP head state (lazy; mtp_lane_alloc)
    swap(mtp_.kv, s.mtp_kv);
    swap(mtp_.idx_kcache, s.mtp_idx_kcache);
    swap(mtp_.blk_keys, s.mtp_blk_keys);
    swap(mtp_.blk_done, s.mtp_blk_done);
    swap(mtp_carry_, s.mtp_carry);
    swap(mtp_carry_pos_, s.mtp_carry_pos);
    swap(mtp_have_carry_, s.mtp_have_carry);
}

std::string Qwen4ExpModel::select_lane(uint32_t lane) {
    if (lane == lane_) return {};
    if (lane >= lanes_.size())
        return "qwen4exp select_lane: lane " + std::to_string(lane) + " of " + std::to_string(n_lanes());
    if (spec_verify_) return "qwen4exp select_lane: refused in spec-verify mode";
    if (lane < lane_ready_.size() && !lane_ready_[lane])   // 2026-10-23: a lazy lane's state is made by lane_ensure first
        return "qwen4exp select_lane: lane " + std::to_string(lane) + " is not allocated yet (lane_ensure)";
    // Park the live lane in its slot (which held the placeholder), then take the target's state out of its slot.
    swap_live(lanes_[lane_]);
    swap_live(lanes_[lane]);
    lane_ = lane;
    return {};
}

uint32_t Qwen4ExpModel::lane_ctx(uint32_t lane) const noexcept {
    if (lane == 0 && ctx_limit_) return ctx_limit_;   // (elastic: what lane 0 may grow to, not what it holds now)
    if (lane == lane_) return max_ctx_;
    return lane < lanes_.size() ? lanes_[lane].max_ctx : 0;
}

// ---- 2026-10-23: lazy lanes, and the head's state per lane -------------------------------------------------------------

uint64_t Qwen4ExpModel::mtp_lane_bytes(uint32_t ctx) const noexcept {
    if (!mtp_.loaded) return 0;
    const uint64_t kv  = 2ull * cfg_.n_kv_heads * uint64_t(ctx) * cfg_.head_dim * 2;   // one full-attention layer's K and V
    const uint64_t idx = uint64_t(ctx) * cfg_.indexer_head_dim * 2 + uint64_t(ctx / 4) * cfg_.indexer_head_dim * 4;
    return kv + idx + uint64_t(cfg_.hc_count) * cfg_.hidden * 4;                        // + the carry row
}

// The parked slot of lane `lane` (1..N-1, not live) gets its buffers: the P4 B8 allocation, one lane at a time; the
// arithmetic of q4e_lane_bytes (what the load admitted) is checked against what was allocated.
std::string Qwen4ExpModel::lane_alloc(uint32_t lane) {
    if (lane == 0 || lane >= lanes_.size()) return "qwen4exp lane_alloc: lane " + std::to_string(lane);
    if (lane == lane_) return "qwen4exp lane_alloc: lane " + std::to_string(lane) + " is live";
    auto af = [&](uint64_t n) { void* p = alloc_->malloc(n * 4); owned_.push_back(p); return static_cast<float*>(p); };
    auto ah = [&](uint64_t n) { void* p = alloc_->malloc(n * 2); owned_.push_back(p); return static_cast<sycl::half*>(p); };
    LaneState& s = lanes_[lane];
    const std::string who = "qwen4exp lane " + std::to_string(lane);
    const uint32_t nf = lane_nf_, nl = lane_nl_, lctx = lane_lctx_;
    s.max_ctx = lctx;
    uint64_t got = 0;
    KvCacheConfig lkc{nf, cfg_.n_kv_heads, lctx, cfg_.head_dim, false};
    if (auto e = s.kv.init(*alloc_, lkc); !e.empty()) return who + " kv: " + e;
    DeltaNetStateConfig dc{nl, cfg_.ssm_v_heads, cfg_.ssm_state, cfg_.ssm_state, lane_cc_, cfg_.ssm_conv_kernel};
    if (auto e = s.dn.init(*alloc_, dc); !e.empty()) return who + " dn: " + e;
    const uint64_t se = s.dn.state_elems_per_layer() * uint64_t(nl);
    const uint64_t ce = s.dn.conv_elems_per_layer() * uint64_t(nl);
    got += 2 * s.kv.bytes_per_layer() * uint64_t(nf) + se * 4 + ce * 2;
    if (cfg_.indexer_top_k) {
        s.idx_kcache = ah(uint64_t(nf) * lctx * cfg_.indexer_head_dim);
        s.blk_keys   = af(uint64_t(nf) * (lctx / 4) * cfg_.indexer_head_dim);
        s.blk_done.assign(nf, 0);
        if (!s.idx_kcache || !s.blk_keys) return who + ": indexer alloc failed";
        got += uint64_t(nf) * lctx * cfg_.indexer_head_dim * 2 + uint64_t(nf) * (lctx / 4) * cfg_.indexer_head_dim * 4;
    }
    s.snap_dn_state = af(se);
    s.snap_dn_conv  = ah(ce);
    if (!s.snap_dn_state || !s.snap_dn_conv) return who + ": snapshot alloc failed";
    got += se * 4 + ce * 2;
    if (lane_ple_floats_) {
        s.ple_conv_state = af(lane_ple_floats_);
        s.snap_ple_conv  = af(lane_ple_floats_);
        if (!s.ple_conv_state || !s.snap_ple_conv) return who + ": ple alloc failed";
        got += 2 * lane_ple_floats_ * 4;
    }
    if (got != lane_bytes_)
        return who + ": allocated " + std::to_string(got) + " B, the arithmetic says " + std::to_string(lane_bytes_) + " B";
    return {};
}

// The lane's MTP head state (its KV and indexer caches at the lane's context, the carry row): the live members when
// `lane` is live (lane 0 at the load), else its parked slot.
std::string Qwen4ExpModel::mtp_lane_alloc(uint32_t lane) {
    if (!mtp_.loaded) return {};
    if (lane >= n_lanes()) return "qwen4exp mtp_lane_alloc: lane " + std::to_string(lane);
    const bool live = lane == lane_;
    const uint32_t ctx = live ? max_ctx_ : lanes_[lane].max_ctx;
    KvCache&     kv  = live ? mtp_.kv : lanes_[lane].mtp_kv;
    sycl::half*& idx = live ? mtp_.idx_kcache : lanes_[lane].mtp_idx_kcache;
    float*&      blk = live ? mtp_.blk_keys : lanes_[lane].mtp_blk_keys;
    float*&      car = live ? mtp_carry_ : lanes_[lane].mtp_carry;
    if (kv.ready()) return {};
    auto af = [&](uint64_t n) { void* p = alloc_->malloc(n * 4); owned_.push_back(p); return static_cast<float*>(p); };
    auto ah = [&](uint64_t n) { void* p = alloc_->malloc(n * 2); owned_.push_back(p); return static_cast<sycl::half*>(p); };
    KvCacheConfig mkc{1u, cfg_.n_kv_heads, ctx, cfg_.head_dim, false};
    if (auto e = kv.init(*alloc_, mkc); !e.empty()) return "mtp kv: " + e;
    idx = ah(uint64_t(ctx) * cfg_.indexer_head_dim);
    blk = af(uint64_t(ctx / 4) * cfg_.indexer_head_dim);
    car = af(uint64_t(cfg_.hc_count) * cfg_.hidden);
    if (!idx || !blk || !car) return "mtp lane state alloc failed";
    if (live) { mtp_.blk_done = 0; mtp_have_carry_ = false; }
    else { lanes_[lane].mtp_blk_done = 0; lanes_[lane].mtp_have_carry = false; }
    return {};
}

uint32_t Qwen4ExpModel::ecache_slots_floor() const noexcept {
    uint32_t s = ecache_slots_;
    if (lanes_lazy_) {
        for (uint32_t i = 1; i < lanes_.size(); ++i)
            if (i < lane_ready_.size() && !lane_ready_[i]) s = s > lane_slots_ ? s - lane_slots_ : 0;
        if (mtp_.loaded && !(lane_ == 0 ? mtp_.kv.ready() : lanes_[0].mtp_kv.ready()))
            s = s > mtp_lane0_slots_ ? s - mtp_lane0_slots_ : 0;
    }
    if (const uint32_t g = ctx_grow_slots()) s = s > g ? s - g : 0;   // (elastic context: lane 0 grown to its limit)
    return std::max(1u, s);
}

uint32_t Qwen4ExpModel::rows_max_floor() const noexcept {
    const uint32_t lost = ecache_slots_ - ecache_usable_;   // (the quarantined worst case, as of now)
    const uint32_t f = ecache_slots_floor();
    return q4e_rows_max_group(f > lost ? f - lost : 1u, cfg_.n_experts_used);
}

// ---- 2026-11-10 (evening): the cache's guard against an over-committed card ------------------------------------------------

uint64_t Qwen4ExpModel::vram_free() const {
    if (!alloc_) return 0;
    const sycl::device& dv = alloc_->device();
    if (!dv.has(sycl::aspect::ext_intel_free_memory)) return 0;
    try { return dv.get_info<sycl::ext::intel::info::device::free_memory>(); } catch (const sycl::exception&) { return 0; }
}

std::string Qwen4ExpModel::ecache_ensure_free(uint64_t need) {
    static const bool off = [] { const char* v = std::getenv("IE_Q4E_VRAM_GUARD"); return v && *v == '0'; }();
    if (off || !ecache_slots_ || !sum_slot_ || spec_verify_) return {};
    const uint64_t kLow = 384ull << 20, kBack = 512ull << 20;   // act below 384 MiB free (beyond `need`), restore 512
    const uint64_t free_now = vram_free();
    if (!free_now || free_now >= need + kLow) return {};
    const uint64_t want = need + kBack - free_now;
    uint32_t d = uint32_t((want + sum_slot_ - 1) / sum_slot_);
    const uint32_t floor_slots = uint32_t(kQ4eLaneMinSlots / 2) + 1;
    if (ecache_slots_ <= floor_slots) {
        std::fprintf(stderr, "[qwen4exp] VRAM guard: %.0f MiB free on this card and the expert cache is at its floor (%u slots a layer) -- "
                             "nothing left to give\n", free_now / 1048576.0, ecache_slots_);
        return {};
    }
    d = std::min(d, ecache_slots_ - floor_slots);
    const uint32_t before = ecache_slots_;
    if (auto e = ecache_shrink(d); !e.empty()) { std::fprintf(stderr, "[qwen4exp] VRAM guard: %s\n", e.c_str()); return {}; }
    std::fprintf(stderr, "[qwen4exp] VRAM guard: %.0f MiB free on this card%s -- the expert cache gave %u slots a layer (%u -> %u); "
                         "%.0f MiB free now (IE_Q4E_VRAM_GUARD=0 = off)\n", free_now / 1048576.0,
                 need ? (" with " + std::to_string(need >> 20) + " MiB about to be allocated").c_str() : "", d, before, ecache_slots_,
                 vram_free() / 1048576.0);
    return {};
}

// ---- 2026-11-10: elastic context on lane 0 (the header's note) ---------------------------------------------------------------

// Bytes of lane 0's context-strided buffers at `ctx` tokens: the KV, the indexer caches, the score workspaces beyond what the
// other lanes need anyway, and (with_head) the draft head's KV and indexer caches.
uint64_t Qwen4ExpModel::ctx_bytes(uint32_t ctx, bool with_head) const noexcept {
    const uint64_t nf = ctx_nf_, kvh = cfg_.n_kv_heads, hd = cfg_.head_dim, ihd = cfg_.indexer_top_k ? cfg_.indexer_head_dim : 0;
    uint64_t b = 2 * nf * kvh * uint64_t(ctx) * hd * sizeof(sycl::half);
    b += nf * uint64_t(ctx) * ihd * sizeof(sycl::half) + nf * uint64_t(ctx / 4) * ihd * sizeof(float);
    if (ihd && ctx > ws_ctx_) b += (uint64_t(max_chunk_) + 1) * uint64_t(ctx / 4 - ws_ctx_ / 4) * sizeof(float);
    if (with_head && mtp_.loaded) b += mtp_lane_bytes(ctx);
    return b;
}

uint32_t Qwen4ExpModel::ctx_grow_slots() const noexcept {
    if (!ctx_limit_ || !sum_slot_) return 0;
    const uint32_t cap = lane_ == 0 ? max_ctx_ : (lanes_.empty() ? max_ctx_ : lanes_[0].max_ctx);
    if (cap >= ctx_limit_) return 0;
    return uint32_t((ctx_bytes(ctx_limit_, true) - ctx_bytes(cap, true) + sum_slot_ - 1) / sum_slot_) + 1;
}

std::string Qwen4ExpModel::ctx_reserve(uint32_t need) {
    if (!ctx_limit_) return {};
    const std::string who = "qwen4exp ctx_reserve: ";
    if (lane_ != 0) return who + "lane 0 is not live";
    if (spec_verify_) return who + "refused in spec-verify mode";
    need = std::min(need, ctx_limit_);
    if (need <= max_ctx_) return {};
    const uint32_t old = max_ctx_;
    const uint32_t cap = uint32_t(std::min<uint64_t>(ctx_limit_, (uint64_t(need) + kElasticStep - 1) / kElasticStep * kElasticStep));
    const auto t0 = std::chrono::steady_clock::now();
    sycl::queue& q = alloc_->queue();
    try { q.wait(); if (copyq_) copyq_->wait(); } catch (const sycl::exception& x) { return who + x.what(); }
    const uint32_t nf = ctx_nf_, KVH = cfg_.n_kv_heads, HD = cfg_.head_dim;
    const uint32_t IHD = cfg_.indexer_top_k ? cfg_.indexer_head_dim : 0;
    const bool head = mtp_.loaded && mtp_.kv.ready();
    if (kv_.is_int8() || (head && mtp_.kv.is_int8())) return who + "an int8 KV is not grown";
    {   // refuse BEFORE anything is freed when the cache cannot give the slots (the admission counted them: not expected)
        const uint64_t take0 = ctx_bytes(cap, head) - ctx_bytes(old, head);
        const uint32_t d0 = uint32_t((take0 + sum_slot_ - 1) / std::max<uint64_t>(1, sum_slot_)) + 1;
        if (!sum_slot_ || ecache_slots_ < d0 + kQ4eLaneMinSlots / 2)
            return who + "growing lane 0 from " + std::to_string(old) + " to " + std::to_string(cap) + " tokens needs " + std::to_string(d0) +
                   " expert slots a layer and the cache has " + std::to_string(ecache_slots_);
    }
    auto drop = [&](void* p) {
        if (!p) return;
        if (auto it = std::find(owned_.begin(), owned_.end(), p); it != owned_.end()) owned_.erase(it);
        alloc_->free(p);
    };
    auto af = [&](uint64_t n) { void* p = alloc_->malloc(n * 4); if (p) owned_.push_back(p); return static_cast<float*>(p); };
    auto ah = [&](uint64_t n) { void* p = alloc_->malloc(n * 2); if (p) owned_.push_back(p); return static_cast<sycl::half*>(p); };
    // 1. what the lane holds, packed, to system RAM: rows [0, length) of every (layer, kv head), the indexer's key rows of
    //    the same positions, the block keys made so far -- the main model's and the draft head's
    struct Saved { std::vector<sycl::half> k, v, idx; std::vector<float> blk; std::vector<uint32_t> len, blocks; };
    uint64_t moved = 0;
    auto save = [&](KvCache& kv, uint32_t layers, const sycl::half* idx, const float* blk, const std::vector<uint32_t>& blocks, Saved& sv) {
        sv.len.resize(layers); sv.blocks = blocks;
        uint64_t rows = 0, nblk = 0;
        for (uint32_t l = 0; l < layers; ++l) { sv.len[l] = std::min(kv.length(l), old); rows += sv.len[l]; }
        for (uint32_t l = 0; l < layers && l < blocks.size(); ++l) nblk += std::min(blocks[l], old / 4);
        sv.k.resize(rows * KVH * HD); sv.v.resize(rows * KVH * HD);
        if (IHD && idx) sv.idx.resize(rows * IHD);
        if (IHD && blk) sv.blk.resize(nblk * IHD);
        uint64_t ko = 0, io = 0, bo = 0;
        for (uint32_t l = 0; l < layers; ++l) {
            const uint64_t n = uint64_t(sv.len[l]) * HD;
            for (uint32_t h = 0; h < KVH && n; ++h, ko += n) {
                const uint64_t src = (uint64_t(l) * KVH + h) * old * HD;
                alloc_->d2h(sv.k.data() + ko, kv.k_ptr() + src, n * sizeof(sycl::half));
                alloc_->d2h(sv.v.data() + ko, kv.v_ptr() + src, n * sizeof(sycl::half));
                moved += 2 * n * sizeof(sycl::half);
            }
            if (!sv.idx.empty() && sv.len[l]) {
                alloc_->d2h(sv.idx.data() + io, idx + uint64_t(l) * old * IHD, uint64_t(sv.len[l]) * IHD * sizeof(sycl::half));
                io += uint64_t(sv.len[l]) * IHD;
            }
            if (!sv.blk.empty() && l < blocks.size()) {
                const uint64_t nb = std::min(blocks[l], old / 4);
                if (nb) alloc_->d2h(sv.blk.data() + bo, blk + uint64_t(l) * (old / 4) * IHD, nb * IHD * sizeof(float));
                bo += nb * IHD;
            }
        }
    };
    auto load = [&](KvCache& kv, uint32_t layers, sycl::half* idx, float* blk, const Saved& sv) {
        uint64_t ko = 0, io = 0, bo = 0;
        for (uint32_t l = 0; l < layers; ++l) {
            const uint64_t n = uint64_t(sv.len[l]) * HD;
            for (uint32_t h = 0; h < KVH && n; ++h, ko += n) {
                const uint64_t dst = (uint64_t(l) * KVH + h) * cap * HD;
                alloc_->h2d(kv.k_ptr() + dst, sv.k.data() + ko, n * sizeof(sycl::half));
                alloc_->h2d(kv.v_ptr() + dst, sv.v.data() + ko, n * sizeof(sycl::half));
            }
            kv.set_length(l, sv.len[l]);
            if (!sv.idx.empty() && sv.len[l]) {
                alloc_->h2d(idx + uint64_t(l) * cap * IHD, sv.idx.data() + io, uint64_t(sv.len[l]) * IHD * sizeof(sycl::half));
                io += uint64_t(sv.len[l]) * IHD;
            }
            if (!sv.blk.empty() && l < sv.blocks.size()) {
                const uint64_t nb = std::min(sv.blocks[l], old / 4);
                if (nb) alloc_->h2d(blk + uint64_t(l) * (cap / 4) * IHD, sv.blk.data() + bo, nb * IHD * sizeof(float));
                bo += nb * IHD;
            }
        }
    };
    Saved m, hsv;
    try {
        save(kv_, nf, idx_kcache_, blk_keys_, blk_done_, m);
        if (head) save(mtp_.kv, 1, mtp_.idx_kcache, mtp_.blk_keys, std::vector<uint32_t>{mtp_.blk_done}, hsv);
    } catch (const std::exception& x) { return who + "saving the lane: " + x.what(); }
    // 2. the old buffers back to the device, the difference out of the expert cache, the new ones in their place
    const uint64_t take = ctx_bytes(cap, head) - ctx_bytes(old, head);
    const uint32_t d = uint32_t((take + sum_slot_ - 1) / std::max<uint64_t>(1, sum_slot_)) + 1;
    kv_.free_storage();
    drop(idx_kcache_); idx_kcache_ = nullptr;
    drop(blk_keys_); blk_keys_ = nullptr;
    if (head) { mtp_.kv.free_storage(); drop(mtp_.idx_kcache); mtp_.idx_kcache = nullptr; drop(mtp_.blk_keys); mtp_.blk_keys = nullptr; }
    const bool ws = IHD && cap > ws_ctx_;
    if (ws) { drop(qsa_scores_); qsa_scores_ = nullptr; drop(qsa_scoresT_); qsa_scoresT_ = nullptr; }
    if (d_blkpos3_) { drop(d_blkpos3_); d_blkpos3_ = nullptr; blkpos3_cap_ = 0; }   // (made again at the new context on its next use)
    const uint32_t slots_before = ecache_slots_;
    if (auto e = ecache_shrink(d); !e.empty()) return who + e + " (the lane's state is lost)";
    max_ctx_ = cap;
    KvCacheConfig kc{nf, KVH, cap, HD, false};
    if (auto e = kv_.init(*alloc_, kc); !e.empty()) return who + "kv: " + e;
    if (IHD) {
        idx_kcache_ = ah(uint64_t(nf) * cap * IHD);
        blk_keys_   = af(uint64_t(nf) * (cap / 4) * IHD);
        if (!idx_kcache_ || !blk_keys_) return who + "the indexer caches could not be allocated";
    }
    if (ws) {
        ws_ctx_ = cap;
        qsa_scores_  = af(ws_ctx_ / 4);
        qsa_scoresT_ = af(uint64_t(max_chunk_) * (ws_ctx_ / 4));
        if (!qsa_scores_ || !qsa_scoresT_) return who + "the score workspaces could not be allocated";
    }
    if (head) {
        KvCacheConfig mkc{1u, KVH, cap, HD, false};
        if (auto e = mtp_.kv.init(*alloc_, mkc); !e.empty()) return who + "the head's kv: " + e;
        mtp_.idx_kcache = ah(uint64_t(cap) * cfg_.indexer_head_dim);
        mtp_.blk_keys   = af(uint64_t(cap / 4) * cfg_.indexer_head_dim);
        if (!mtp_.idx_kcache || !mtp_.blk_keys) return who + "the head's indexer caches could not be allocated";
    }
    try {
        load(kv_, nf, idx_kcache_, blk_keys_, m);
        if (head) load(mtp_.kv, 1, mtp_.idx_kcache, mtp_.blk_keys, hsv);
        q.wait();
    } catch (const std::exception& x) { return who + "restoring the lane: " + x.what(); }
    if (mtp_.loaded && lanes_lazy_) mtp_lane0_slots_ = uint32_t((mtp_lane_bytes(max_ctx_) + sum_slot_ - 1) / std::max<uint64_t>(1, sum_slot_)) + 1;
    std::fprintf(stderr, "[qwen4exp] elastic context: lane 0 grown %u -> %u tokens (of %u) for a need of %u; %.2f GiB of its rows moved, "
                         "the expert cache gave %u slots a layer (%u -> %u), %.0f ms\n", old, cap, ctx_limit_, need, moved / 1073741824.0,
                 d, slots_before, ecache_slots_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return {};
}

std::string Qwen4ExpModel::lane_ensure(uint32_t lane) {
    const uint32_t n = n_lanes();
    if (lane >= n) return "qwen4exp lane_ensure: lane " + std::to_string(lane) + " of " + std::to_string(n);
    if (spec_verify_) return "qwen4exp lane_ensure: refused in spec-verify mode";
    const bool head0 = lane == 0 && mtp_.loaded && lanes_lazy_ && !(lane_ == 0 ? mtp_.kv.ready() : lanes_[0].mtp_kv.ready());
    if (lane_ready(lane) && !head0) return {};
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t d = lane == 0 ? mtp_lane0_slots_ : lane_slots_;
    const uint32_t before = ecache_slots_;
    if (lane == 0) {
        if (auto e = ecache_shrink(d); !e.empty()) return e;
        if (auto e = mtp_lane_alloc(0); !e.empty()) return e;
    } else {
        if (lane == lane_) if (auto e = select_lane(0); !e.empty()) return e;   // (lane 0 is always ready)
        if (auto e = ecache_shrink(d); !e.empty()) return e;
        if (auto e = lane_alloc(lane); !e.empty()) return e;
        if (mtp_.loaded) if (auto e = mtp_lane_alloc(lane); !e.empty()) return e;
        lane_ready_[lane] = 1;
        if (auto e = select_lane(lane); !e.empty()) return e;
        reset_state();   // a fresh sequence: the DeltaNet state zeroed, the head's record empty
    }
    std::fprintf(stderr, "[qwen4exp] lane %u awake%s: the expert cache gave back %u slots a layer (%u -> %u, %u usable), %.0f ms\n",
                 lane, lane == 0 ? " (its head state)" : "", d, before, ecache_slots_, ecache_usable_,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return {};
}

// d slots a layer back to the device: every layer's cache buffer is freed and a smaller one made in its place, EMPTY
// (the residents stream back in through the next steps' misses: a few hundred MB a card, a once-per-lane event), then
// the page-alias self-test runs over the new buffers as it did at the load (the alias moves with the layout). The
// residents cannot be carried over: the test tags every word of every buffer (a first version compacted them into the
// new buffers and then tested -- every expert came out as tag words, every reply empty). No step may be in flight on
// this stage (the lanes' serial turn drains the pipe).
std::string Qwen4ExpModel::ecache_shrink(uint32_t d) {
    if (d == 0) return {};
    if (ecache_slots_ < d + kQ4eLaneMinSlots / 2)
        return "qwen4exp ecache_shrink: " + std::to_string(ecache_slots_) + " slots a layer cannot give " + std::to_string(d);
    sycl::queue& q = alloc_->queue();
    try { q.wait(); if (copyq_) copyq_->wait(); } catch (const sycl::exception& x) { return x.what(); }
    const uint32_t C = ecache_slots_, N = C - d;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t residents = 0;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        ECache& ec = ecache_[L];
        if (!ec.base) continue;
        for (int32_t e : ec.expert_in) residents += e >= 0;
        if (auto it = std::find(owned_.begin(), owned_.end(), ec.base); it != owned_.end()) owned_.erase(it);
        alloc_->free(ec.base);
        ec.base = alloc_->malloc(uint64_t(N) * ec.slot_bytes);
        if (!ec.base) return "qwen4exp ecache_shrink: layer " + std::to_string(L) + ": the smaller cache buffer failed";
        owned_.push_back(ec.base);
        std::fill(ec.slot_of.begin(), ec.slot_of.end(), int16_t(-1));
        ec.expert_in.assign(N, -1);
        ec.last_use.assign(N, 0);
        ec.prot.assign(N, 0); ec.n_prot = 0;
    }
    ecache_slots_ = N;
    ecache_usable_ = N;
    pf_pin_mask_.clear();
    ecache_alias_test();   // (quarantines over the new buffers; sets ecache_usable_)
    std::fprintf(stderr, "[qwen4exp] expert cache: %u -> %u slots/layer, %u residents dropped (they stream back in); %.0f ms with the "
                         "alias test\n", C, N, residents,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return dr_init();   // the slot table follows the new buffers
}

std::string Qwen4ExpModel::vck_alloc(bool ple) {
    if (vck_cap_ >= 8) return {};
    constexpr uint32_t CAP = 8;
    const uint64_t se_all = dn_.state_elems_per_layer() * dn_.config().n_layers_linear;
    const uint64_t ce_all = dn_.conv_elems_per_layer() * dn_.config().n_layers_linear;
    vck_dn_state_ = static_cast<float*>(alloc_->malloc(uint64_t(CAP) * se_all * sizeof(float)));
    vck_dn_conv_  = static_cast<sycl::half*>(alloc_->malloc(uint64_t(CAP) * ce_all * sizeof(sycl::half)));
    if (!vck_dn_state_ || !vck_dn_conv_) return "qwen4exp: verify checkpoint alloc failed";
    owned_.push_back(vck_dn_state_);
    owned_.push_back(vck_dn_conv_);
    if (ple) {
        vck_ple_conv_ = static_cast<float*>(alloc_->malloc(uint64_t(CAP) * kPleStateRows * q4e_ple_si(cfg_) * sizeof(float)));
        if (!vck_ple_conv_) return "qwen4exp: verify ple ckpt alloc failed";
        owned_.push_back(vck_ple_conv_);
    }
    vck_cap_ = CAP;
    return {};
}

std::string Qwen4ExpModel::mtp_ingest_row(int32_t token, uint32_t pos, uint32_t row) {
    if (!mtp_lane_ready()) return "mtp: the lane has no head state (lane_ensure)";
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden, hc = cfg_.hc_count;
    const float eps = cfg_.rms_eps;
    const float* wrow = wide_ + uint64_t(row) * hc * H;
    if (!mtp_have_carry_) {   // nothing to pair the row with yet: it becomes the carry
        q.memcpy(mtp_carry_, wrow, uint64_t(hc) * H * 4).wait();
        mtp_carry_pos_ = pos; mtp_have_carry_ = true;
        return {};
    }
    // the carry (position carry_pos) paired with `token` (the token at carry_pos + 1): mtp_ingest's T = 1 step
    q.memcpy(mtp_wide_, mtp_carry_, uint64_t(hc) * H * 4).wait();
    mtp_group_norm_f16(q, mtp_wide_, mtp_.pre_fc_norm_hidden, mtp_x16_, 1, H, hc, eps);
    gemm_fp16(q, mtp_x16_, mtp_.fc_hidden, gemm_c_, hc, H, H);
    cast_fp32_to_fp16(q, gemm_c_, mtp_x16_, uint64_t(hc) * H);
    q.memcpy(d_tokens_, &token, sizeof(int32_t)).wait();
    embed_rows(&token, 1);
    rms_norm_f32w(q, emb_, mtp_.pre_fc_norm_embed, emb_, 1, H, eps);
    gemm_fp16(q, emb_, mtp_.fc_embed, gemm_c_, 1, H, H);
    cast_fp32_to_fp16(q, gemm_c_, mtp_e16_, uint64_t(H));
    mtp_fuse_add(q, mtp_x16_, mtp_e16_, mtp_wide_, 1, H, hc);
    if (auto e = mtp_layer_fwd(1, mtp_carry_pos_, /*kv_only=*/std::getenv("IE_Q4E_MTP_INGEST_FULL") == nullptr); !e.empty()) return e;
    q.memcpy(mtp_carry_, wrow, uint64_t(hc) * H * 4).wait();
    mtp_carry_pos_ = pos; mtp_have_carry_ = true;
    return {};
}

std::string Qwen4ExpModel::load_mtp(const GgufReader& mg,
                                    const GgufReader* main_g) {
    // Binds the head from either file layout (qwen4exp_mtp_nextn_block in qwen4exp.hpp): the converter's mtp-head.gguf
    // (scripts/mtp_to_gguf.py; mtp.* names, F16/F32) or llama.cpp's nextn export (blk.<B>.* and blk.<B>.nextn.*, any dtype
    // dequant_tensor_fp32 reads -- unsloth's are Q8_0 with BF16 indexer projections; 2026-11-07). 2-D projections transpose
    // to the gemv_fp16 [K, N] layout, HC mats stay GGUF-native (kernel contract), expert banks go device-resident (Q8_0 SoA
    // by default) with per-expert [K, N] transpose.
    if (cfg_.is_dense_ffn())
        return "qwen4exp MTP: the draft head binds a MoE block; a dense-FFN model's head is not wired yet (plain decode runs)";
    sycl::queue& q = alloc_->queue();
    if (!has_embed() && main_g) {
        // Tail-of-pipeline stage: pull token_embd for the MTP embed path.
        // Dequant->F16 upload (UD files quantize the embedding table); the
        // head stage's loader does the same normalization.
        const GgufTensorInfo* te = main_g->find_tensor("token_embd.weight");
        if (!te) return "mtp: main gguf missing token_embd.weight";
        std::vector<float> tf;
        if (auto e = dequant_tensor_fp32(te, tf); !e.empty()) return e;
        std::vector<sycl::half> th(tf.size());
        for (size_t i = 0; i < tf.size(); ++i) th[i] = sycl::half(tf[i]);
        void* d = alloc_->malloc(th.size() * 2);
        if (!d) return "mtp: token_embd malloc";
        q.memcpy(d, th.data(), th.size() * 2).wait();
        owned_.push_back(d);
        token_embd = static_cast<sycl::half*>(d);
        dev_bytes_ += th.size() * 2;
    }
    const int nextn_blk = qwen4exp_mtp_nextn_block(mg);
    if (nextn_blk < 0 && !mg.find_tensor("mtp.pre_fc_norm_hidden.weight"))
        return "mtp: neither an engine mtp-head.gguf (mtp.* tensors) nor a llama.cpp nextn export (qwen4exp.nextn_predict_layers "
               ">= 1 and blk.<block_count - nextn_predict_layers>.nextn.eh_proj.weight)";
    if (nextn_blk >= 0)
        std::fprintf(stderr, "[qwen4exp] MTP head: llama.cpp nextn layout (blk.%d.*, the fusion as nextn.eh_proj)\n", nextn_blk);
    auto find = [&](const char* n) { return mg.find_tensor(qwen4exp_mtp_tensor_name(n, nextn_blk)); };
    std::vector<float> f32;
    auto up_f32 = [&](const char* n, float** dst) -> std::string {
        const GgufTensorInfo* t = find(n);
        if (!t) return std::string("mtp: missing ") + n;
        if (auto e = dequant_tensor_fp32(t, f32); !e.empty()) return e;
        void* d = alloc_->malloc(f32.size() * 4);
        if (!d) return "mtp: malloc f32";
        q.memcpy(d, f32.data(), f32.size() * 4).wait();
        owned_.push_back(d);
        *dst = static_cast<float*>(d);
        dev_bytes_ += f32.size() * 4;
        return {};
    };
    auto up_f16 = [&](const char* n, sycl::half** dst, bool trans_kn) -> std::string {
        const GgufTensorInfo* t = find(n);
        if (!t) return std::string("mtp: missing ") + n;
        if (auto e = dequant_tensor_fp32(t, f32); !e.empty()) return e;
        std::vector<sycl::half> h16(f32.size());
        if (trans_kn && t->n_dims == 2) {
            const uint64_t K = t->shape[0], N = t->shape[1];
            for (uint64_t nn = 0; nn < N; ++nn)
                for (uint64_t k = 0; k < K; ++k)
                    h16[k * N + nn] = sycl::half(f32[nn * K + k]);
        } else {
            for (size_t i = 0; i < f32.size(); ++i) h16[i] = sycl::half(f32[i]);
        }
        void* d = alloc_->malloc(h16.size() * 2);
        if (!d) return "mtp: malloc f16";
        q.memcpy(d, h16.data(), h16.size() * 2).wait();
        owned_.push_back(d);
        *dst = static_cast<sycl::half*>(d);
        dev_bytes_ += h16.size() * 2;
        return {};
    };
    Mtp& m = mtp_;
    std::string e;
    if (!(e = up_f32("mtp.pre_fc_norm_hidden.weight", &m.pre_fc_norm_hidden)).empty()) return e;
    if (!(e = up_f32("mtp.pre_fc_norm_embedding.weight", &m.pre_fc_norm_embed)).empty()) return e;
    if (nextn_blk < 0) {
        if (!(e = up_f16("mtp.fc_hidden.weight", &m.fc_hidden, true)).empty()) return e;
        if (!(e = up_f16("mtp.fc_embedding.weight", &m.fc_embed, true)).empty()) return e;
    } else {
        // nextn.eh_proj [in 2H, out H] = [fc_embedding | fc_hidden]: dequantise once, split into the two [K, N] operands
        const GgufTensorInfo* t = find("mtp.eh_proj.weight");
        if (!t) return "mtp: missing nextn.eh_proj.weight";
        const uint32_t H = cfg_.hidden;
        if (t->n_dims != 2 || t->shape[0] != 2ull * H || t->shape[1] != H) return "mtp: nextn.eh_proj.weight is not [2*hidden, hidden]";
        if (auto e2 = dequant_tensor_fp32(t, f32); !e2.empty()) return e2;
        std::vector<sycl::half> he(uint64_t(H) * H), hh(uint64_t(H) * H);
        qwen4exp_mtp_split_eh_proj(f32.data(), H, he.data(), hh.data());
        auto upload = [&](const std::vector<sycl::half>& h, sycl::half** dst) -> std::string {
            void* d = alloc_->malloc(h.size() * 2);
            if (!d) return "mtp: malloc f16";
            q.memcpy(d, h.data(), h.size() * 2).wait();
            owned_.push_back(d);
            *dst = static_cast<sycl::half*>(d);
            dev_bytes_ += h.size() * 2;
            return {};
        };
        if (!(e = upload(he, &m.fc_embed)).empty()) return e;
        if (!(e = upload(hh, &m.fc_hidden)).empty()) return e;
    }
    Qwen4ExpLayer& w = m.lw;
    if (!(e = up_f16("mtp.attn_q.weight", &w.attn_q, true)).empty()) return e;
    if (!(e = up_f16("mtp.attn_k.weight", &w.attn_k, true)).empty()) return e;
    if (!(e = up_f16("mtp.attn_v.weight", &w.attn_v, true)).empty()) return e;
    if (!(e = up_f16("mtp.attn_output.weight", &w.attn_output, true)).empty()) return e;
    if (!(e = up_f32("mtp.attn_q_norm.weight", &w.attn_q_norm)).empty()) return e;
    if (!(e = up_f32("mtp.attn_k_norm.weight", &w.attn_k_norm)).empty()) return e;
    if (!(e = up_f16("mtp.indexer.q_proj.weight", &w.idx_q_proj, true)).empty()) return e;
    if (!(e = up_f16("mtp.indexer.k_proj.weight", &w.idx_k_proj, true)).empty()) return e;
    if (!(e = up_f32("mtp.indexer.q_norm.weight", &w.idx_q_norm)).empty()) return e;
    if (!(e = up_f32("mtp.indexer.k_norm.weight", &w.idx_k_norm)).empty()) return e;
    for (const char* side : {"attn", "ffn"}) {
        char b1[64], b2[64], b3[64], b4[64];
        std::snprintf(b1, 64, "mtp.hc_%s_norm.weight", side);
        std::snprintf(b2, 64, "mtp.hc_%s_down.weight", side);
        std::snprintf(b3, 64, "mtp.hc_%s_up.weight", side);
        std::snprintf(b4, 64, "mtp.hc_%s_inject.weight", side);
        const bool at = side[0] == 'a';
        if (!(e = up_f32(b1, at ? &w.hc_attn_norm : &w.hc_ffn_norm)).empty()) return e;
        if (!(e = up_f16(b2, at ? &w.hc_attn_down : &w.hc_ffn_down, false)).empty()) return e;
        if (!(e = up_f16(b3, at ? &w.hc_attn_up : &w.hc_ffn_up, false)).empty()) return e;
        if (!(e = up_f32(b4, at ? &w.hc_attn_inject : &w.hc_ffn_inject)).empty()) return e;
    }
    // Router downcast to F16 [K,N] like the backbone.
    if (!(e = up_f16("mtp.ffn_gate_inp.weight", &w.ffn_gate_inp, true)).empty()) return e;
    if (!(e = up_f16("mtp.ffn_gate_inp_shexp.weight", &w.ffn_gate_inp_shexp, false)).empty()) return e;
    if (!(e = up_f16("mtp.ffn_gate_shexp.weight", &w.ffn_gate_shexp, true)).empty()) return e;
    if (!(e = up_f16("mtp.ffn_up_shexp.weight", &w.ffn_up_shexp, true)).empty()) return e;
    if (!(e = up_f16("mtp.ffn_down_shexp.weight", &w.ffn_down_shexp, true)).empty()) return e;
    // Expert banks: device-resident F16, per-expert [K, N] transpose so the
    // cache-slot compute path's F16 branch (gemv_fp16) consumes them.
    auto up_bank = [&](const char* n, Qwen4ExpLayer::BankView& bv) -> std::string {
        const GgufTensorInfo* t = find(n);
        // (2026-11-08) a fused gate/up bank ([K, 2F, E], each expert's gate rows then its up rows) gives either half
        uint32_t half = UINT32_MAX;
        if (!t) {
            const std::string s(n);
            const bool g = s == "mtp.ffn_gate_exps.weight", u = s == "mtp.ffn_up_exps.weight";
            if ((g || u) && (t = find("mtp.ffn_gate_up_exps.weight")) != nullptr) {
                if (t->n_dims != 3 || (t->shape[1] % 2) != 0) return "mtp: ffn_gate_up_exps is not a [K, 2F, E] bank";
                half = g ? 0u : 1u;
            }
        }
        if (!t) return std::string("mtp: missing ") + n;
        if (auto e2 = dequant_tensor_fp32(t, f32); !e2.empty()) return e2;
        const uint32_t K = uint32_t(t->shape[0]), N = uint32_t(t->shape[1]) / (half == UINT32_MAX ? 1u : 2u);
        const uint32_t E = uint32_t(t->shape[2]);
        if (half != UINT32_MAX) {   // keep this half's N rows of every expert: [E][N][K], the separate bank's layout
            std::vector<float> h(uint64_t(E) * N * K);
            for (uint32_t ex = 0; ex < E; ++ex)
                std::memcpy(h.data() + uint64_t(ex) * N * K, f32.data() + (uint64_t(ex) * 2 + half) * N * K,
                            uint64_t(N) * K * sizeof(float));
            f32.swap(h);
        }
        // 2026-10-22: Q8_0 SoA by default (IE_Q4E_MTP_EXPERTS=f16 = the F16 bank): per expert, each output row's K
        // values in blocks of 32 with an fp16 scale (amax / 127), the natural [N][K] order the SoA GEMV reads. The F16
        // bank cost the tail card 4.8 GiB = 81 expert slots at ctx 262000 (a ~10 % slower plain step); this is half.
        static const bool q8_bank = [] { const char* v = std::getenv("IE_Q4E_MTP_EXPERTS"); return !(v && std::string(v) == "f16"); }();
        if (q8_bank && K % 32 == 0) {
            const uint32_t bpc = K / 32;
            std::vector<int8_t> qs(uint64_t(E) * N * K);
            std::vector<uint16_t> ds(uint64_t(E) * N * bpc);
            const uint32_t nt = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2));
            std::vector<std::thread> ts;
            for (uint32_t wk = 0; wk < nt; ++wk) ts.emplace_back([&, wk] {
                for (uint32_t ex = wk; ex < E; ex += nt) {
                    const float* src = f32.data() + uint64_t(ex) * K * N;
                    int8_t* qd = qs.data() + uint64_t(ex) * N * K;
                    uint16_t* dd = ds.data() + uint64_t(ex) * N * bpc;
                    for (uint64_t nn = 0; nn < N; ++nn)
                        for (uint32_t b = 0; b < bpc; ++b) {
                            const float* x = src + nn * K + uint64_t(b) * 32;
                            float amax = 0.f;
                            for (uint32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
                            const sycl::half dh = sycl::half(amax / 127.f);
                            const float d2 = float(dh), inv = d2 > 0.f ? 1.f / d2 : 0.f;
                            dd[nn * bpc + b] = sycl::bit_cast<uint16_t>(dh);
                            int8_t* o = qd + nn * K + uint64_t(b) * 32;
                            for (uint32_t i = 0; i < 32; ++i) {
                                const int v = int(std::lrintf(x[i] * inv));
                                o[i] = int8_t(std::max(-127, std::min(127, v)));
                            }
                        }
                }
            });
            for (auto& th : ts) th.join();
            void* dq = alloc_->malloc(qs.size());
            void* dsc = alloc_->malloc(ds.size() * 2);
            if (!dq || !dsc) return "mtp: q8 bank malloc";
            q.memcpy(dq, qs.data(), qs.size());
            q.memcpy(dsc, ds.data(), ds.size() * 2);
            q.wait();
            owned_.push_back(dq); owned_.push_back(dsc);
            bv.q8 = static_cast<const int8_t*>(dq);
            bv.q8d = static_cast<const uint16_t*>(dsc);
            bv.f16 = nullptr; bv.raw = nullptr;
            bv.dt = DType::kQ8_0;
            bv.K = K; bv.N = N;
            bv.slice_bytes = uint64_t(N) * K + uint64_t(N) * bpc * 2;
            dev_bytes_ += qs.size() + ds.size() * 2;
            return {};
        }
        std::vector<sycl::half> h16(f32.size());
        for (uint32_t ex = 0; ex < E; ++ex) {
            const float* src = f32.data() + uint64_t(ex) * K * N;
            sycl::half*  d2  = h16.data() + uint64_t(ex) * K * N;
            for (uint64_t nn = 0; nn < N; ++nn)
                for (uint64_t k = 0; k < K; ++k)
                    d2[k * N + nn] = sycl::half(src[nn * K + k]);
        }
        void* d = alloc_->malloc(h16.size() * 2);
        if (!d) return "mtp: bank malloc";
        q.memcpy(d, h16.data(), h16.size() * 2).wait();
        owned_.push_back(d);
        bv.f16 = static_cast<const sycl::half*>(d);   // DEVICE pointer (resident)
        bv.raw = nullptr;
        bv.dt = DType::kF16;
        bv.K = K; bv.N = N;
        bv.slice_bytes = uint64_t(K) * N * 2;
        dev_bytes_ += h16.size() * 2;
        return {};
    };
    if (!(e = up_bank("mtp.ffn_gate_exps.weight", w.gate_bv)).empty()) return e;
    if (!(e = up_bank("mtp.ffn_up_exps.weight", w.up_bv)).empty()) return e;
    if (!(e = up_bank("mtp.ffn_down_exps.weight", w.down_bv)).empty()) return e;
    if (!(e = up_f32("mtp.out_hc_norm.weight", &m.out_hc_norm)).empty()) return e;
    if (!(e = up_f16("mtp.out_hc_down.weight", &m.out_hc_down, false)).empty()) return e;
    if (!(e = up_f16("mtp.out_hc_up.weight", &m.out_hc_up, false)).empty()) return e;
    m.loaded = true;
    return {};
}

std::string Qwen4ExpModel::logits_rows(uint32_t T, sycl::half* out) {
    if (!lm_head && !lmh_q8.qs) return "logits_rows: no lm_head on this stage";
    sycl::queue& q = alloc_->queue();
    const uint32_t V = cfg_.vocab, H = cfg_.hidden;
    // T is tiny (K_spec+1); rows-batched with the T=1 leaf's per-row order —
    // one ~1.3 GB lm_head read for all rows instead of one per row, each row
    // still bit-identical to its solo gemv (lossless contract). Under
    // IE_Q4E_DENSE_Q8 the reference lane's lm_head is the int-dot path, so
    // verify rows must take the (row-exact batched) int-dot kernel too.
    static const bool use_q8_lmh = qwen4exp_dense_q8();
    if (use_q8_lmh && lmh_q8.qs && dense_a16()) {
        // ANY T: the rows kernel chunks at 16 internally.
        gemv_q8_0_soa_f16_rows(q, mixed_, lmh_q8.qs, lmh_q8.d, out, H, V, T);
    } else if (use_q8_lmh && lmh_q8.qs) {
        // ANY T via 16-chunks (kernel T_MAX): under q8 residency the F16
        // lm_head pointer is NULL, so this branch must cover every T (the
        // 2026-08-27 DEVICE_LOST: T=512 fell to gemv_fp16_rows(nullptr)).
        quantize_q8_1(q, mixed_, act_q8T_, T * H);
        for (uint32_t t0 = 0; t0 < T; t0 += 16) {
            const uint32_t tn = std::min(16u, T - t0);
            gemv_q8_0_soa_q8_batched_sel(q,
                static_cast<const uint8_t*>(act_q8T_) +
                    uint64_t(t0) * (H / 32) * sizeof(block_q8_1x),
                lmh_q8.qs, lmh_q8.d, out + uint64_t(t0) * V, H, V, tn);
        }
    } else {
        // 8-row groups: one lm_head read per group instead of per row
        // (row-exact rows kernel), any T.
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            const uint32_t tn = std::min(8u, T - t0);
            if (tn >= 2)
                gemv_fp16_rows(q, mixed_ + uint64_t(t0) * H, H, lm_head,
                               out + uint64_t(t0) * V, V, H, V, tn);
            else
                gemv_fp16(q, mixed_ + uint64_t(t0) * H, lm_head,
                          out + uint64_t(t0) * V, H, V);
        }
    }
    q.wait();
    return {};
}

// ---- MTP draft head (speculative decode) ---------------------------------

// One full QSA decoder layer over mtp_wide_ [T,4,H] at absolute positions
// [start_pos, start_pos+T). Reuses the model's scratch buffers (never live at
// the same time as a backbone forward) and the same op kernels; the expert
// bank is DEVICE-resident F16, so the MoE loop reads slices directly.
std::string Qwen4ExpModel::mtp_layer_fwd(uint32_t T, uint32_t start_pos, bool kv_only) {
    sycl::queue& q = alloc_->queue();
    const Qwen4ExpLayer& w = mtp_.lw;
    const uint32_t H = cfg_.hidden, HD = cfg_.head_dim;
    const uint32_t NQ = cfg_.n_q_heads * HD, NKV = cfg_.n_kv_heads * HD;
    const uint32_t EF = cfg_.expert_ffn, SEF = cfg_.shared_expert_ffn;
    const float eps = cfg_.rms_eps;
    {   // positions buffer for this range
        std::vector<int32_t> pos(T);
        for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(start_pos + t);
        q.memcpy(d_pos_, pos.data(), T * sizeof(int32_t)).wait();
    }
    auto proj = [&](const sycl::half* X, const sycl::half* W, sycl::half* Y,
                    uint32_t K, uint32_t N) {
        if (T == 1) { gemv_fp16(q, X, W, Y, K, N); return; }
        gemm_fp16(q, X, W, gemm_c_, T, N, K);
        cast_fp32_to_fp16(q, gemm_c_, Y, uint64_t(T) * N);
    };
    // hc attn mix
    if (T > 16 && hc_prefill_gemm() && w.hc_attn_down_t)
        qwen4_hc_mix_prefill(q, mtp_wide_, w.hc_attn_norm, w.hc_attn_down_t,
                    w.hc_attn_up_t, w.hc_attn_inject, xn_ws_, hc_x16_,
                    hc_lo16_, gemm_c_, mixed_, inj_,
                    T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
    else
        qwen4_hc_mix_v2(q, mtp_wide_, w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up,
                    w.hc_attn_inject, xn_ws_, lo_ws_, mixed_, inj_,
                    T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
    // attention (own KV/idx caches)
    proj(mixed_, w.attn_q, qg_, H, NQ * 2);
    proj(mixed_, w.attn_k, ak_, H, NKV);
    proj(mixed_, w.attn_v, av_, H, NKV);
    split_q_gate_per_head(q, qg_, aq_, agate_, T, cfg_.n_q_heads, HD);
    rms_norm_f32w(q, aq_, w.attn_q_norm, aq_, T * cfg_.n_q_heads, HD, eps);
    rms_norm_f32w(q, ak_, w.attn_k_norm, ak_, T * cfg_.n_kv_heads, HD, eps);
    rope_partial(q, aq_, d_pos_, aq_, T, cfg_.n_q_heads, HD, cfg_.rope_dim, cfg_.rope_theta);
    rope_partial(q, ak_, d_pos_, ak_, T, cfg_.n_kv_heads, HD, cfg_.rope_dim, cfg_.rope_theta);
    sycl::half* kc = mtp_.kv.k_ptr();
    sycl::half* vc = mtp_.kv.v_ptr();
    const uint32_t dense_ok = q4e_dense_ok_override() ? q4e_dense_ok_override() : cfg_.indexer_top_k ? cfg_.indexer_top_k + 3 : UINT32_MAX;
    // indexer maintenance (side cache + block keys)
    if (cfg_.indexer_top_k) {
        const uint32_t IHD = cfg_.indexer_head_dim;
        const uint32_t IQW = cfg_.indexer_n_heads * IHD;
        proj(mixed_, w.idx_q_proj, idx_q_, H, IQW);
        proj(mixed_, w.idx_k_proj, idx_kraw_, H, IHD);
        rms_norm_f32w(q, idx_q_, w.idx_q_norm, idx_q_, T * cfg_.indexer_n_heads, IHD, eps);
        rope_partial(q, idx_q_, d_pos_, idx_q_, T, cfg_.indexer_n_heads, IHD,
                     cfg_.rope_dim, cfg_.rope_theta);
        if (start_pos < mtp_.blk_done * 4) mtp_.blk_done = start_pos / 4;   // rewind
        q.memcpy(mtp_.idx_kcache + uint64_t(start_pos) * IHD, idx_kraw_,
                 uint64_t(T) * IHD * sizeof(sycl::half));
        const uint32_t nb_tot = (start_pos + T) / 4;
        if (nb_tot > mtp_.blk_done) {
            qsa_pool_norm_rope(q, mtp_.idx_kcache, w.idx_k_norm, mtp_.blk_keys,
                               mtp_.blk_done, nb_tot - mtp_.blk_done,
                               cfg_.rope_theta, eps);
            mtp_.blk_done = nb_tot;
        }
    }
    if (start_pos + T <= dense_ok) {
        if (T > 1)
            full_attention_fa2_prefill_tile_gemma(q, aq_, ak_, av_, kc, vc,
                attn_out_, T, start_pos, cfg_.n_q_heads, cfg_.n_kv_heads, HD,
                max_ctx_, 0);
        else
            full_attention(q, aq_, ak_, av_, kc, vc, attn_out_, T, start_pos,
                           cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_);
    } else {
        mtp_.kv.append(q, 0, start_pos, T, ak_, av_);
        const uint32_t IQW = cfg_.indexer_n_heads * cfg_.indexer_head_dim;
        const uint32_t kblk = cfg_.indexer_top_k / 4;
        if (T > 1) {
            const uint32_t nb_max = (start_pos + T) / 4;
            qsa_score_batched(q, idx_q_, IQW, mtp_.blk_keys,
                              qsa_scoresT_, max_ctx_ / 4, d_pos_, nb_max, T);
            ds4_indexer_topk(q, qsa_scoresT_, d_pos_, qsa_blk_selT_,
                             T, max_ctx_ / 4, kblk, 4);
            qsa_expand_sel_batched(q, qsa_blk_selT_, kblk, kblk, kblk,
                                   d_pos_, qsa_selT_, qsa_sel_cap_,
                                   qsa_nselT_, T);
            for (uint32_t g0 = 0; g0 < T; g0 += 64) {
                const uint32_t gT = std::min(64u, T - g0);
                qsa_attend_fused_grp(q, aq_ + uint64_t(g0) * NQ, kc, vc,
                    qsa_selT_ + uint64_t(g0) * qsa_sel_cap_, qsa_sel_cap_,
                    qsa_nselT_ + g0, attn_out_ + uint64_t(g0) * NQ, qsa_partG_,
                    cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_, gT);
            }
        } else
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t pos = start_pos + t;
            const uint32_t n_vis = (pos + 1) / 4;
            const bool select = n_vis > kblk;
            if (select) {
                qsa_score(q, idx_q_ + uint64_t(t) * IQW, mtp_.blk_keys,
                          qsa_scores_, n_vis);
                ds4_indexer_topk(q, qsa_scores_, d_pos_ + t, qsa_blk_sel_,
                                 1, n_vis, kblk, 4);
            }
            qsa_expand_sel(q, select ? qsa_blk_sel_ : nullptr, kblk,
                           int32_t(pos), qsa_sel_, qsa_nsel_);
            qsa_gather_n(q, kc, vc, qsa_gk_, qsa_gv_, qsa_sel_, qsa_nsel_,
                         qsa_sel_cap_, cfg_.n_kv_heads, HD, max_ctx_, qsa_sel_cap_);
            qsa_attend_splitk(q, aq_ + uint64_t(t) * NQ, qsa_gk_, qsa_gv_,
                              qsa_nsel_, attn_out_ + uint64_t(t) * NQ, qsa_part_,
                              cfg_.n_q_heads, cfg_.n_kv_heads, HD, qsa_sel_cap_);
        }
    }
    mtp_.kv.set_length(0, start_pos + T);
    if (kv_only) return {};   // ingest: everything below only makes this row's layer output, which nothing reads
    sigmoid_gate(q, attn_out_, agate_, attn_out_, uint64_t(T) * NQ);
    proj(attn_out_, w.attn_output, blockout_, NQ, H);
    qwen4_hc_combine(q, mtp_wide_, blockout_, inj_, T, H, cfg_.hc_count);
    // hc ffn mix + MoE on the resident F16 banks
    if (T > 16 && hc_prefill_gemm() && w.hc_ffn_down_t)
        qwen4_hc_mix_prefill(q, mtp_wide_, w.hc_ffn_norm, w.hc_ffn_down_t,
                    w.hc_ffn_up_t, w.hc_ffn_inject, xn_ws_, hc_x16_,
                    hc_lo16_, gemm_c_, mixed_, inj_,
                    T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
    else
        qwen4_hc_mix_v2(q, mtp_wide_, w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up,
                    w.hc_ffn_inject, xn_ws_, lo_ws_, mixed_, inj_,
                    T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
    {
        gemm_fp16(q, mixed_, w.ffn_gate_inp, gemm_c_, T, cfg_.n_experts, H);
        std::vector<float> rall(uint64_t(T) * cfg_.n_experts);
        q.memcpy(rall.data(), gemm_c_, rall.size() * 4).wait();
        std::vector<std::pair<uint32_t, float>> tk;
        q.memset(moe_accT_, 0, uint64_t(T) * H * sizeof(float));
        for (uint32_t t = 0; t < T; ++t) {
            route_from_logits(rall.data() + uint64_t(t) * cfg_.n_experts,
                              cfg_.n_experts, cfg_.n_experts_used, tk);
            const sycl::half* x = mixed_ + uint64_t(t) * H;
            for (const auto& [ex, wgt] : tk) {
                if (w.gate_bv.q8) {   // the Q8_0 SoA bank (2026-10-22): gate / up [EF][H], down [H][EF]
                    gemv_q8_0_soa_f16_g(q, x, w.gate_bv.q8 + uint64_t(ex) * EF * H, w.gate_bv.q8d + uint64_t(ex) * EF * (H / 32), moe_g_, H, EF);
                    gemv_q8_0_soa_f16_g(q, x, w.up_bv.q8 + uint64_t(ex) * EF * H, w.up_bv.q8d + uint64_t(ex) * EF * (H / 32), moe_u_, H, EF);
                    swiglu(q, moe_g_, moe_u_, moe_h_, EF);
                    gemv_q8_0_soa_f16_g(q, moe_h_, w.down_bv.q8 + uint64_t(ex) * H * EF, w.down_bv.q8d + uint64_t(ex) * H * (EF / 32), moe_y_, EF, H);
                } else {
                    const sycl::half* gp = w.gate_bv.f16 + uint64_t(ex) * H * EF;
                    const sycl::half* up = w.up_bv.f16 + uint64_t(ex) * H * EF;
                    const sycl::half* dp = w.down_bv.f16 + uint64_t(ex) * EF * H;
                    gemv_fp16(q, x, gp, moe_g_, H, EF);
                    gemv_fp16(q, x, up, moe_u_, H, EF);
                    swiglu(q, moe_g_, moe_u_, moe_h_, EF);
                    gemv_fp16(q, moe_h_, dp, moe_y_, EF, H);
                }
                axpy_f16_to_f32(q, moe_accT_ + uint64_t(t) * H, moe_y_, wgt, H);
            }
            gemv_fp16(q, x, w.ffn_gate_shexp, sh_g_, H, SEF);
            gemv_fp16(q, x, w.ffn_up_shexp,   sh_u_, H, SEF);
            swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
            gemv_fp16(q, sh_h_, w.ffn_down_shexp, sh_y_, SEF, H);
            gemv_fp16(q, x, w.ffn_gate_inp_shexp, sh_s_, H, 1);
            sigmoid_scalar_axpy(q, moe_accT_ + uint64_t(t) * H, sh_y_, sh_s_, H);
        }
        cast_f32_to_f16(q, moe_accT_, blockout_, uint64_t(T) * H);
    }
    qwen4_hc_combine(q, mtp_wide_, blockout_, inj_, T, H, cfg_.hc_count);
    return {};
}

std::string Qwen4ExpModel::mtp_ingest(const int32_t* tokens_host, uint32_t T,
                                      uint32_t start_pos) {
    if (!mtp_.loaded || T == 0) return {};
    if (!mtp_.kv.ready()) return "mtp: the lane has no head state (lane_ensure)";   // (2026-10-23: lazy lanes)
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden, hc = cfg_.hc_count;
    const float eps = cfg_.rms_eps;
    // Rows: optional carry (prev chunk's last position, fused with tokens[0]),
    // then positions start_pos..start_pos+T-2 fused with tokens[1..T).
    const uint32_t nc = mtp_have_carry_ ? 1u : 0u;
    const uint32_t nr = nc + (T - 1);
    if (nr == 0) {
        q.memcpy(mtp_carry_, wide_ + uint64_t(T - 1) * hc * H,
                 uint64_t(hc) * H * 4).wait();
        mtp_carry_pos_ = start_pos + T - 1;
        mtp_have_carry_ = true;
        return {};
    }
    // Assemble the raw wide inputs into mtp_wide_ (carry + chunk rows).
    if (nc)
        q.memcpy(mtp_wide_, mtp_carry_, uint64_t(hc) * H * 4);
    if (T > 1)
        q.memcpy(mtp_wide_ + uint64_t(nc) * hc * H, wide_,
                 uint64_t(T - 1) * hc * H * 4);
    q.wait();
    // Fusion: xh = fc_hidden(GN(wide)) per stream; xe = fc_embed(RMS(embed)).
    mtp_group_norm_f16(q, mtp_wide_, mtp_.pre_fc_norm_hidden, mtp_x16_, nr, H, hc, eps);
    gemm_fp16(q, mtp_x16_, mtp_.fc_hidden, gemm_c_, nr * hc, H, H);
    cast_fp32_to_fp16(q, gemm_c_, mtp_x16_, uint64_t(nr) * hc * H);
    {   // embed rows for tokens[0..nr): shifted stream
        std::vector<int32_t> et(nr);
        for (uint32_t i = 0; i < nr; ++i) et[i] = tokens_host[i + (nc ? 0 : 1)];
        q.memcpy(d_tokens_, et.data(), nr * sizeof(int32_t)).wait();
        embed_rows(et.data(), nr);
        rms_norm_f32w(q, emb_, mtp_.pre_fc_norm_embed, emb_, nr, H, eps);
        gemm_fp16(q, emb_, mtp_.fc_embed, gemm_c_, nr, H, H);
        cast_fp32_to_fp16(q, gemm_c_, mtp_e16_, uint64_t(nr) * H);
    }
    mtp_fuse_add(q, mtp_x16_, mtp_e16_, mtp_wide_, nr, H, hc);
    const uint32_t first_pos = nc ? mtp_carry_pos_ : start_pos;
    if (auto e = mtp_layer_fwd(nr, first_pos, /*kv_only=*/std::getenv("IE_Q4E_MTP_INGEST_FULL") == nullptr); !e.empty()) return e;
    // Carry the chunk's last row for the next chunk / the draft step.
    q.memcpy(mtp_carry_, wide_ + uint64_t(T - 1) * hc * H,
             uint64_t(hc) * H * 4).wait();
    mtp_carry_pos_ = start_pos + T - 1;
    mtp_have_carry_ = true;
    return {};
}

std::string Qwen4ExpModel::mtp_draft(int32_t t_next, uint32_t pos, uint32_t K,
                                     int32_t* draft,
                                     const std::function<int32_t(sycl::half*, uint32_t)>* pick, uint32_t* n_drafted) {
    if (!mtp_.loaded || !mtp_have_carry_) return "mtp: no context";
    if (!mtp_.kv.ready()) return "mtp: the lane has no head state (lane_ensure)";   // (2026-10-23: lazy lanes)
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden, hc = cfg_.hc_count;
    const float eps = cfg_.rms_eps;
    int32_t tok = t_next;
    uint32_t drafted = 0;
    if (n_drafted) *n_drafted = 0;
    // Draft step k runs the MTP layer at row position (carry_pos + k).
    auto mt_now = [] { return std::chrono::steady_clock::now(); };
    static const bool mtp_stats = [] { const char* v = std::getenv("IE_Q4E_MTP_STATS"); return v && *v == '1'; }();   // (drains the queue 3x a step)
    auto mt_mark = [&](double& acc, std::chrono::steady_clock::time_point& t) {
        if (!mtp_stats) return;
        q.wait();
        const auto n = mt_now(); acc += std::chrono::duration<double>(n - t).count(); t = n;
    };
    for (uint32_t k = 0; k < K; ++k) {
        auto mt_t = mt_now();
        struct StepEnd { Qwen4ExpModel* m; std::chrono::steady_clock::time_point* t; bool on; ~StepEnd() {
            if (!on) return;
            m->t_mtp_head += std::chrono::duration<double>(std::chrono::steady_clock::now() - *t).count(); ++m->n_mtp_steps; } } step_end{this, &mt_t, mtp_stats};
        if (k == 0)
            q.memcpy(mtp_wide_, mtp_carry_, uint64_t(hc) * H * 4).wait();
        // else: mtp_wide_ already holds the previous step's layer OUTPUT wide.
        mtp_group_norm_f16(q, mtp_wide_, mtp_.pre_fc_norm_hidden, mtp_x16_, 1, H, hc, eps);
        gemm_fp16(q, mtp_x16_, mtp_.fc_hidden, gemm_c_, hc, H, H);
        cast_fp32_to_fp16(q, gemm_c_, mtp_x16_, uint64_t(hc) * H);
        q.memcpy(d_tokens_, &tok, sizeof(int32_t)).wait();
        embed_rows(&tok, 1);
        rms_norm_f32w(q, emb_, mtp_.pre_fc_norm_embed, emb_, 1, H, eps);
        gemv_fp16(q, emb_, mtp_.fc_embed, mtp_e16_, H, H);
        mtp_fuse_add(q, mtp_x16_, mtp_e16_, mtp_wide_, 1, H, hc);
        mt_mark(t_mtp_pre, mt_t);
        if (auto e = mtp_layer_fwd(1, mtp_carry_pos_ + k); !e.empty()) return e;
        mt_mark(t_mtp_layer, mt_t);
        // Prediction head: GR-read mixer -> shared lm_head -> greedy token.
        qwen4_hc_mix_v2(q, mtp_wide_, mtp_.out_hc_norm, mtp_.out_hc_down,
                        mtp_.out_hc_up, nullptr, xn_ws_, lo_ws_, mixed_, nullptr,
                        1, H, hc, cfg_.hc_low_rank, eps);
        if (lmh_q8.qs && qwen4exp_dense_q8() && dense_a16()) {
            gemv_q8_0_soa_f16_g(q, mixed_, lmh_q8.qs, lmh_q8.d, logits_,
                                H, cfg_.vocab);
        } else if (lmh_q8.qs && qwen4exp_dense_q8()) {
            quantize_q8_1(q, mixed_, act_q8_, H);
            gemv_q8_0_soa_q8_g_sel(q, act_q8_, lmh_q8.qs, lmh_q8.d, logits_, H, cfg_.vocab);
        } else {
            // Draft vocab cap (IE_Q4E_DRAFT_VCAP, default 65536): drafts
            // over a prefix vocab; misses only lower accept rate.
            // Default OFF: the 64K cap halved draft cost but collapsed
            // accept 1.78 -> 1.56 (k0 87 -> 80) — this model's outputs lean
            // on high token ids (74455/79790 argmaxes observed). Opt-in env.
            static const uint32_t vcap = [] {
                const char* e = std::getenv("IE_Q4E_DRAFT_VCAP");
                return e ? uint32_t(std::atoi(e)) : 0u;
            }();
            const uint32_t nv = (vcap && vcap < cfg_.vocab && !pick) ? vcap : cfg_.vocab;
            gemv_fp16_ld(q, mixed_, lm_head, cfg_.vocab, logits_, H, nv);
            int32_t am = 0;
            if (pick) am = (*pick)(logits_, k);
            else {
                sample_argmax(q, logits_, d_tokens_ + (max_chunk_ - 1), nv);
                q.memcpy(&am, d_tokens_ + (max_chunk_ - 1), sizeof(int32_t)).wait();
            }
            if (am == -2) break;   // the gate: no more rows this round
            if (am < 0) return "mtp draft: the pick failed";
            draft[k] = am;
            tok = am;
            ++drafted;
            continue;
        }
        // Device argmax + 4-byte D2H (was a 500 KB full-vocab D2H + host
        // scan per step). Draft-only: a tie-break difference vs the host
        // reference argmax can only change a PROPOSAL, never the output.
        int32_t am = 0;
        if (pick) am = (*pick)(logits_, k);
        else {
            sample_argmax(q, logits_, d_tokens_ + (max_chunk_ - 1), cfg_.vocab);
            q.memcpy(&am, d_tokens_ + (max_chunk_ - 1), sizeof(int32_t)).wait();
        }
        if (am == -2) break;   // the gate: no more rows this round
        if (am < 0) return "mtp draft: the pick failed";
        draft[k] = am;
        tok = am;
        ++drafted;
    }
    if (n_drafted) *n_drafted = drafted;
    // Rewind the speculative MTP rows: the verify forward re-ingests the
    // accepted positions properly (position-indexed caches overwrite).
    mtp_.kv.set_length(0, mtp_carry_pos_);
    if (mtp_.blk_done * 4 > mtp_carry_pos_) mtp_.blk_done = mtp_carry_pos_ / 4;
    return {};
}

namespace {
// P4 B15: SlotStateT's buffers: a vector always resizes; pinned host bytes may fail to allocate
bool q4e_slot_resize(std::vector<uint8_t>& b, size_t n) { b.resize(n); return true; }
bool q4e_slot_resize(Qwen4ExpModel::PinnedBytes& b, size_t n) { return b.resize(n); }
}  // namespace

template <class Buf>
std::string Qwen4ExpModel::stash_slot(SlotStateT<Buf>& s, uint32_t depth) {
    if (mtp_.loaded) return "qwen4exp stash: MTP state not stashable (no spec+parallel)";
    sycl::queue& q = alloc_->queue();
    s.depth = 0;
    // KV: pack rows [0, depth) per (full layer, kv head) — live cache strided
    // by max_ctx, stash packed by depth (the 27B HostSlotStash copy shape).
    const KvCacheConfig& kc = kv_.config();
    if (kc.use_int8) return "qwen4exp stash: int8-kv unsupported";
    {
        const uint64_t slice  = uint64_t(depth) * kc.head_dim * sizeof(sycl::half);
        const uint64_t stride = uint64_t(kc.max_ctx) * kc.head_dim;   // halves
        const uint64_t nsl    = uint64_t(kc.n_layers_full) * kc.n_kv_heads;
        if (!q4e_slot_resize(s.kv_k, nsl * slice) || !q4e_slot_resize(s.kv_v, nsl * slice))
            return "qwen4exp stash: host buffer alloc failed (kv)";
        for (uint64_t sl = 0; sl < nsl; ++sl) {
            q.memcpy(s.kv_k.data() + sl * slice, kv_.k_ptr() + sl * stride, slice);
            q.memcpy(s.kv_v.data() + sl * slice, kv_.v_ptr() + sl * stride, slice);
        }
    }
    // QSA indexer caches (flat [nf][max_ctx or max_ctx/4][idx_hd]).
    if (idx_kcache_) {
        const uint32_t nf = uint32_t(blk_done_.size());
        const uint32_t ihd = cfg_.indexer_head_dim;
        const uint64_t kslice  = uint64_t(depth) * ihd * sizeof(sycl::half);
        const uint64_t kstride = uint64_t(max_ctx_) * ihd;             // halves
        const uint32_t nblk    = (depth + 3) / 4;
        const uint64_t bslice  = uint64_t(nblk) * ihd * sizeof(float);
        const uint64_t bstride = uint64_t(max_ctx_ / 4) * ihd;        // floats
        if (!q4e_slot_resize(s.idxk, uint64_t(nf) * kslice) || !q4e_slot_resize(s.blkk, uint64_t(nf) * bslice))
            return "qwen4exp stash: host buffer alloc failed (indexer)";
        for (uint32_t l = 0; l < nf; ++l) {
            q.memcpy(s.idxk.data() + uint64_t(l) * kslice,
                     idx_kcache_ + uint64_t(l) * kstride, kslice);
            q.memcpy(s.blkk.data() + uint64_t(l) * bslice,
                     blk_keys_ + uint64_t(l) * bstride, bslice);
        }
    }
    // DeltaNet + PLE (the snapshot() walk, into host buffers).
    {
        const uint64_t sb = dn_.state_elems_per_layer() *
                            dn_.config().n_layers_linear * sizeof(float);
        const uint64_t cb = dn_.conv_elems_per_layer() *
                            dn_.config().n_layers_linear * sizeof(sycl::half);
        if (!q4e_slot_resize(s.dns, sb) || !q4e_slot_resize(s.dnc, cb))
            return "qwen4exp stash: host buffer alloc failed (deltanet)";
        q.memcpy(s.dns.data(), dn_.state_ptr(), sb);
        q.memcpy(s.dnc.data(), dn_.conv_state_ptr(), cb);
    }
    if (ple_conv_state_) {
        const uint64_t pb = uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float);
        if (!q4e_slot_resize(s.ple, pb)) return "qwen4exp stash: host buffer alloc failed (ple)";
        q.memcpy(s.ple.data(), ple_conv_state_, pb);
    }
    q.wait();   // D2H must land before the caller releases the turn gate
    s.hist = ple_hist_;
    s.blk_done = blk_done_;
    s.depth = depth;
    return {};
}

template <class Buf>
std::string Qwen4ExpModel::unstash_slot(const SlotStateT<Buf>& s) {
    if (!s.depth) return "qwen4exp unstash: empty slot";
    // (P4 B15: a slot restored into another lane -- the rows must fit this lane's capacity; the copies use its strides)
    if (s.depth >= max_ctx_) return "qwen4exp unstash: depth " + std::to_string(s.depth) + " >= this lane's capacity " + std::to_string(max_ctx_);
    sycl::queue& q = alloc_->queue();
    const KvCacheConfig& kc = kv_.config();
    {
        const uint64_t slice  = uint64_t(s.depth) * kc.head_dim * sizeof(sycl::half);
        const uint64_t stride = uint64_t(kc.max_ctx) * kc.head_dim;
        const uint64_t nsl    = uint64_t(kc.n_layers_full) * kc.n_kv_heads;
        for (uint64_t sl = 0; sl < nsl; ++sl) {
            q.memcpy(kv_.k_ptr() + sl * stride, s.kv_k.data() + sl * slice, slice);
            q.memcpy(kv_.v_ptr() + sl * stride, s.kv_v.data() + sl * slice, slice);
        }
    }
    if (idx_kcache_ && !s.idxk.empty()) {
        const uint32_t nf = uint32_t(blk_done_.size());
        const uint32_t ihd = cfg_.indexer_head_dim;
        const uint64_t kslice  = uint64_t(s.depth) * ihd * sizeof(sycl::half);
        const uint64_t kstride = uint64_t(max_ctx_) * ihd;
        const uint32_t nblk    = (s.depth + 3) / 4;
        const uint64_t bslice  = uint64_t(nblk) * ihd * sizeof(float);
        const uint64_t bstride = uint64_t(max_ctx_ / 4) * ihd;
        for (uint32_t l = 0; l < nf; ++l) {
            q.memcpy(idx_kcache_ + uint64_t(l) * kstride,
                     s.idxk.data() + uint64_t(l) * kslice, kslice);
            q.memcpy(blk_keys_ + uint64_t(l) * bstride,
                     s.blkk.data() + uint64_t(l) * bslice, bslice);
        }
    }
    {
        const uint64_t sb = dn_.state_elems_per_layer() *
                            dn_.config().n_layers_linear * sizeof(float);
        const uint64_t cb = dn_.conv_elems_per_layer() *
                            dn_.config().n_layers_linear * sizeof(sycl::half);
        q.memcpy(dn_.state_ptr(), s.dns.data(), sb);
        q.memcpy(dn_.conv_state_ptr(), s.dnc.data(), cb);
    }
    if (ple_conv_state_ && !s.ple.empty())
        q.memcpy(ple_conv_state_, s.ple.data(),
                 uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float));
    q.wait();
    ple_hist_ = s.hist;
    blk_done_ = s.blk_done;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (full_idx_[L] >= 0) kv_.set_length(uint32_t(full_idx_[L]), s.depth);
    return {};
}

template std::string Qwen4ExpModel::stash_slot<std::vector<uint8_t>>(SlotStateT<std::vector<uint8_t>>&, uint32_t);
template std::string Qwen4ExpModel::unstash_slot<std::vector<uint8_t>>(const SlotStateT<std::vector<uint8_t>>&);
template std::string Qwen4ExpModel::stash_slot<Qwen4ExpModel::PinnedBytes>(SlotStateT<PinnedBytes>&, uint32_t);
template std::string Qwen4ExpModel::unstash_slot<Qwen4ExpModel::PinnedBytes>(const SlotStateT<PinnedBytes>&);

std::string Qwen4ExpModel::snapshot(uint32_t depth) {
    sycl::queue& q = alloc_->queue();
    const uint64_t se = dn_.state_elems_per_layer() * dn_.config().n_layers_linear;
    const uint64_t ce = dn_.conv_elems_per_layer() * dn_.config().n_layers_linear;
    if (!snap_dn_state_) {
        snap_dn_state_ = static_cast<float*>(alloc_->malloc(se * sizeof(float)));
        snap_dn_conv_  = static_cast<sycl::half*>(alloc_->malloc(ce * sizeof(sycl::half)));
        if (!snap_dn_state_ || !snap_dn_conv_) return "qwen4exp snapshot: alloc failed";
        owned_.push_back(snap_dn_state_);
        owned_.push_back(snap_dn_conv_);
        if (ple_conv_state_) {
            snap_ple_conv_ = static_cast<float*>(
                alloc_->malloc(uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float)));
            if (!snap_ple_conv_) return "qwen4exp snapshot: ple alloc failed";
            owned_.push_back(snap_ple_conv_);
        }
    }
    q.memcpy(snap_dn_state_, dn_.state_ptr(), se * sizeof(float));
    q.memcpy(snap_dn_conv_, dn_.conv_state_ptr(), ce * sizeof(sycl::half));
    if (ple_conv_state_)
        q.memcpy(snap_ple_conv_, ple_conv_state_,
                 uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float));
    q.wait();
    snap_ple_hist_ = ple_hist_;
    snap_blk_done_ = blk_done_;
    snap_depth_    = depth;
    return {};
}

std::string Qwen4ExpModel::restore() {
    if (!snap_depth_) return "qwen4exp restore: no snapshot";
    sycl::queue& q = alloc_->queue();
    const uint64_t se = dn_.state_elems_per_layer() * dn_.config().n_layers_linear;
    const uint64_t ce = dn_.conv_elems_per_layer() * dn_.config().n_layers_linear;
    q.memcpy(dn_.state_ptr(), snap_dn_state_, se * sizeof(float));
    q.memcpy(dn_.conv_state_ptr(), snap_dn_conv_, ce * sizeof(sycl::half));
    if (ple_conv_state_ && snap_ple_conv_)
        q.memcpy(ple_conv_state_, snap_ple_conv_,
                 uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float));
    q.wait();
    ple_hist_ = snap_ple_hist_;
    blk_done_ = snap_blk_done_;
    // KV + QSA idx caches are position-indexed: rewinding is just the depth
    // markers (rows beyond the snapshot depth get overwritten on refill).
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (full_idx_[L] >= 0) kv_.set_length(uint32_t(full_idx_[L]), snap_depth_);
    return {};
}

// P4 B56: snapshot() / restore() over a second slot (a lookup round's rollback).
std::string Qwen4ExpModel::look_snapshot(uint32_t depth) {
    sycl::queue& q = alloc_->queue();
    const uint64_t se = dn_.state_elems_per_layer() * dn_.config().n_layers_linear;
    const uint64_t ce = dn_.conv_elems_per_layer() * dn_.config().n_layers_linear;
    if (!look_dn_state_) {
        look_dn_state_ = static_cast<float*>(alloc_->malloc(se * sizeof(float)));
        look_dn_conv_  = static_cast<sycl::half*>(alloc_->malloc(ce * sizeof(sycl::half)));
        if (!look_dn_state_ || !look_dn_conv_) return "qwen4exp look_snapshot: alloc failed";
        owned_.push_back(look_dn_state_);
        owned_.push_back(look_dn_conv_);
        if (ple_conv_state_) {
            look_ple_conv_ = static_cast<float*>(alloc_->malloc(uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float)));
            if (!look_ple_conv_) return "qwen4exp look_snapshot: ple alloc failed";
            owned_.push_back(look_ple_conv_);
        }
    }
    q.memcpy(look_dn_state_, dn_.state_ptr(), se * sizeof(float));
    q.memcpy(look_dn_conv_, dn_.conv_state_ptr(), ce * sizeof(sycl::half));
    if (ple_conv_state_) q.memcpy(look_ple_conv_, ple_conv_state_, uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float));
    q.wait();
    look_ple_hist_ = ple_hist_;
    look_blk_done_ = blk_done_;
    look_depth_    = depth;
    look_have_     = true;
    return {};
}

std::string Qwen4ExpModel::look_restore() {
    if (!look_have_) return "qwen4exp look_restore: no snapshot";
    sycl::queue& q = alloc_->queue();
    const uint64_t se = dn_.state_elems_per_layer() * dn_.config().n_layers_linear;
    const uint64_t ce = dn_.conv_elems_per_layer() * dn_.config().n_layers_linear;
    q.memcpy(dn_.state_ptr(), look_dn_state_, se * sizeof(float));
    q.memcpy(dn_.conv_state_ptr(), look_dn_conv_, ce * sizeof(sycl::half));
    if (ple_conv_state_ && look_ple_conv_)
        q.memcpy(ple_conv_state_, look_ple_conv_, uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float));
    q.wait();
    ple_hist_ = look_ple_hist_;
    blk_done_ = look_blk_done_;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (full_idx_[L] >= 0) kv_.set_length(uint32_t(full_idx_[L]), look_depth_);
    return {};
}

// P4 B62: look_snapshot / look_restore over pinned host memory (pinned: a pageable host copy stalls, see the bank views).
std::string Qwen4ExpModel::state_save(StateCopy& c, uint32_t depth) {
    sycl::queue& q = alloc_->queue();
    const uint64_t se = dn_.state_elems_per_layer() * dn_.config().n_layers_linear * sizeof(float);
    const uint64_t ce = dn_.conv_elems_per_layer() * dn_.config().n_layers_linear * sizeof(sycl::half);
    const uint64_t pe = ple_conv_state_ ? uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float) : 0;
    c.depth = 0;
    c.dn_state.bind(&q); c.dn_conv.bind(&q); c.ple_conv.bind(&q);
    if ((se && !c.dn_state.resize(se)) || (ce && !c.dn_conv.resize(ce)) || (pe && !c.ple_conv.resize(pe)))
        return "qwen4exp state_save: pinned host alloc failed";
    if (se) q.memcpy(c.dn_state.data(), dn_.state_ptr(), se);
    if (ce) q.memcpy(c.dn_conv.data(), dn_.conv_state_ptr(), ce);
    if (pe) q.memcpy(c.ple_conv.data(), ple_conv_state_, pe);
    q.wait();
    c.hist = ple_hist_;
    c.blk_done = blk_done_;
    c.depth = depth;
    return {};
}

std::string Qwen4ExpModel::state_restore(const StateCopy& c) {
    if (!c.depth) return "qwen4exp state_restore: no copy";
    sycl::queue& q = alloc_->queue();
    if (c.dn_state.size()) q.memcpy(dn_.state_ptr(), c.dn_state.data(), c.dn_state.size());
    if (c.dn_conv.size())  q.memcpy(dn_.conv_state_ptr(), c.dn_conv.data(), c.dn_conv.size());
    if (c.ple_conv.size() && ple_conv_state_) q.memcpy(ple_conv_state_, c.ple_conv.data(), c.ple_conv.size());
    q.wait();
    ple_hist_ = c.hist;
    blk_done_ = c.blk_done;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (full_idx_[L] >= 0) kv_.set_length(uint32_t(full_idx_[L]), c.depth);
    return {};
}

std::string Qwen4ExpModel::commit_verify(uint32_t n_commit) {
    if (!vck_T_) return "commit_verify: no verify forward captured";
    if (n_commit == 0 || n_commit > vck_T_) return "commit_verify: bad n_commit";
    sycl::queue& q = alloc_->queue();
    const uint64_t se_all = dn_.state_elems_per_layer() *
                            dn_.config().n_layers_linear;
    const uint64_t ce_all = dn_.conv_elems_per_layer() *
                            dn_.config().n_layers_linear;
    const uint64_t s = n_commit - 1;   // slab s = state after verify row s
    q.memcpy(dn_.state_ptr(), vck_dn_state_ + s * se_all, se_all * sizeof(float));
    q.memcpy(dn_.conv_state_ptr(), vck_dn_conv_ + s * ce_all,
             ce_all * sizeof(sycl::half));
    if (ple_conv_state_ && vck_ple_conv_)
        q.memcpy(ple_conv_state_,
                 vck_ple_conv_ + s * uint64_t(kPleStateRows) * q4e_ple_si(cfg_),
                 uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * sizeof(float));
    q.wait();
    if (cfg_.has_ple()) {
        // Adopt the history AFTER the committed row; the conv_state handle
        // is slot-owned, not part of the checkpoint.
        ple_hist_.h1 = vck_ple_hist_[s].h1;
        ple_hist_.h2 = vck_ple_hist_[s].h2;
    }
    // KV + pooled-key markers rewind exactly like restore(): rows past the
    // committed depth get overwritten on the next append.
    const uint32_t depth = vck_pos_ + n_commit;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (full_idx_[L] >= 0) kv_.set_length(uint32_t(full_idx_[L]), depth);
    for (auto& bd : blk_done_)
        if (bd * 4 > depth) bd = depth / 4;
    vck_T_ = 0;
    return {};
}

std::string Qwen4ExpModel::alloc_wide_bank2() {
    if (wide_alt_) return {};
    if (!wide_bank0_) return "qwen4exp wide_bank2: init_runtime first";
    void* p = alloc_->malloc(uint64_t(max_chunk_) * cfg_.hc_count * cfg_.hidden *
                             sizeof(float));
    if (!p) return "qwen4exp wide_bank2: device alloc failed";
    owned_.push_back(p);
    wide_alt_ = static_cast<float*>(p);
    return {};
}

std::string Qwen4ExpModel::set_vision(const float* rows_f32, uint32_t t0,
                                      uint32_t n_rows) {
    if (!rows_f32 || !n_rows) return "qwen4exp set_vision: empty rows";
    if (t0 + n_rows > max_ctx_) return "qwen4exp set_vision: span past max_ctx";
    const uint32_t H = cfg_.hidden;
    const size_t row0 = vis_rows_.size() / H;
    vis_rows_.resize(vis_rows_.size() + size_t(n_rows) * H);
    for (size_t i = 0; i < size_t(n_rows) * H; ++i)
        vis_rows_[row0 * H + i] = sycl::half(rows_f32[i]);
    vis_spans_.push_back({t0, n_rows, uint32_t(row0)});
    return {};
}

void Qwen4ExpModel::set_mrope(const int32_t* pos3, uint32_t n_total,
                              int32_t delta) {
    mrope3_.assign(pos3, pos3 + size_t(3) * n_total);
    mrope_n_ = n_total;
    mrope_delta_ = delta;
}

void Qwen4ExpModel::reset_state() {
    sycl::queue& q = alloc_->queue();
    vis_spans_.clear();
    vis_rows_.clear();
    mrope_n_ = 0;
    mrope_delta_ = 0;
    kv_.reset();
    dn_.reset(q);
    std::fill(blk_done_.begin(), blk_done_.end(), 0u);
    snap_depth_ = 0;
    if (mtp_.loaded) {
        mtp_.kv.reset();
        mtp_.blk_done = 0;
        mtp_have_carry_ = false;
    }
    if (cfg_.has_ple() && ple_conv_state_) {
        ple_hist_.reset(cfg_.ple_eos_token);
        ple_hist_.conv_state = ple_conv_state_;
        q.memset(ple_conv_state_, 0, uint64_t(kPleStateRows) * q4e_ple_si(cfg_) * 4).wait();
    }
}

// P4 B49: a prefill chunk's DeltaNet recurrence through deltanet_scan_prefill (ie/prefill_gemm.hpp; fp32 rounding
// order only). On by default; IE_Q4E_DN_SCAN=0 = deltanet_recurrence.
namespace {
bool q4e_dn_scan_on() {
    static const bool on = [] {
        const char* e = std::getenv("IE_Q4E_DN_SCAN");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}
}  // namespace

// P4 B49: a prefill chunk's attention through full_attention_prefill_gemm (two oneDNN matmuls and a softmax): the
// dense form while every key is visible, the masked form (_sel) over the indexer's selected keys up to
// IE_Q4E_ATTN_GEMM_MAXCTX keys of context. On by default; IE_Q4E_ATTN_GEMM=0 = the tile / gathering kernels.
namespace {
bool q4e_attn_gemm_on() {
    static const bool on = [] {
        const char* e = std::getenv("IE_Q4E_ATTN_GEMM");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}
uint32_t q4e_attn_gemm_maxctx() {
    static const uint32_t v = [] {
        const char* e = std::getenv("IE_Q4E_ATTN_GEMM_MAXCTX");
        const int n = e ? std::atoi(e) : 65536;
        return n > 0 ? uint32_t(n) : 65536u;
    }();
    return v;
}
}  // namespace

// IE_Q4E_PFPROF=1 (P4 B49): where a prefill's time goes inside run_block, summed over both stages and printed at
// exit. Every mark waits on the stage's queue (the stages keep their own clocks: stage B runs on its own host
// thread), so read it as shares, not as a speed. Only chunks of more than 16 rows are counted.
namespace {
struct Q4ePfProf {
    enum Kind { kPle, kHc, kProj, kDnScan, kDnOther, kAttnPrep, kAttn, kMoe, kCount };
    using clk = std::chrono::steady_clock;
    const bool on = std::getenv("IE_Q4E_PFPROF") != nullptr;
    std::mutex mu;
    double ms[kCount] = {};
    uint64_t rows = 0;
    std::unordered_map<const void*, clk::time_point> last;
    void start(const void* who, sycl::queue& q, uint32_t T) {
        if (!on) return;
        q.wait();
        std::lock_guard<std::mutex> g(mu);
        last[who] = clk::now();
        rows += T;
    }
    void mark(const void* who, sycl::queue& q, Kind k) {
        if (!on) return;
        q.wait();
        const auto n = clk::now();
        std::lock_guard<std::mutex> g(mu);
        auto it = last.find(who);
        if (it == last.end()) return;
        ms[k] += std::chrono::duration<double, std::milli>(n - it->second).count();
        it->second = n;
    }
    ~Q4ePfProf() {
        if (!on) return;
        static const char* names[kCount] = {"PLE", "HC mix / combine", "projections (matmul)", "DeltaNet scan",
                                            "DeltaNet other", "attention prep + index", "attention", "MoE + shared expert"};
        double tot = 0;
        for (double v : ms) tot += v;
        std::fprintf(stderr, "[qwen4exp PFPROF] %llu layer-rows, %.1f ms (wait-bracketed, both stages)\n",
                     (unsigned long long)rows, tot);
        for (int k = 0; k < kCount; ++k)
            std::fprintf(stderr, "  %-24s %9.1f ms  %5.1f%%\n", names[k], ms[k], tot > 0 ? 100.0 * ms[k] / tot : 0.0);
    }
};
Q4ePfProf g_q4e_pf;
}  // namespace

void Qwen4ExpModel::run_block(uint32_t L, uint32_t T, uint32_t start_pos,
                              const int32_t* tokens_host, ParityCapture* cap) {
    sycl::queue& q = alloc_->queue();
    const bool pf_on = g_q4e_pf.on && T > 16;
    auto pf = [&](Q4ePfProf::Kind k) { if (pf_on) g_q4e_pf.mark(this, q, k); };
    if (pf_on) g_q4e_pf.start(this, q, T);
    const uint32_t H = cfg_.hidden, D = cfg_.hc_count * H;
    const uint32_t SI = cfg_.ssm_inner, SKH = cfg_.ssm_k_heads, SVH = cfg_.ssm_v_heads;
    const uint32_t SHD = cfg_.ssm_state, CC = SI + 2u * SKH * SHD, KW = SKH * SHD;
    const uint32_t HD = cfg_.head_dim, NQ = cfg_.n_q_heads * HD, NKV = cfg_.n_kv_heads * HD;
    const uint32_t EF = cfg_.expert_ffn, SEF = cfg_.shared_expert_ffn;
    const float eps = cfg_.rms_eps;
    const float qscale = 1.0f / std::sqrt(float(SHD));
    const uint64_t per_layer_kv = uint64_t(cfg_.n_kv_heads) * max_ctx_ * HD;
    (void)D; (void)KW;
    std::vector<sycl::half> rout16(cfg_.n_experts);
    std::vector<float>      rout32(cfg_.n_experts);
    std::vector<std::pair<uint32_t, float>> topk;
    const Qwen4ExpLayer& w = layers_[L];
    auto grab = [&](sycl::half* dst, const sycl::half* src) {
        if (dst) { q.wait(); q.memcpy(dst, src, uint64_t(T) * H * 2).wait(); }
    };
    // Batched projection: gemv at T==1, gemm_fp16 (+fp32->f16 cast) at T>1.
    // oneDNN measured SLOWER on these tall-skinny projection GEMMs (chunk-2
    // prefill 11.6 s plain vs 13.6 s oneDNN, 2026-08-27 A/B) — default OFF,
    // IE_Q4E_ONEDNN=1 re-enables for future shape regimes.
    static const bool use_onednn = std::getenv("IE_Q4E_ONEDNN") != nullptr;
    // Spec-verify: the batch must reproduce T sequential T=1 steps BIT-EXACTLY
    // (the verify rows ARE the greedy reference chain). gemm's fp reduction
    // order + the fp32->f16 recast both differ from the decode gemv — per-row
    // gemv leaves are required (the qwen35_split.cpp lossless lesson).
    const bool sv = spec_verify_ && T <= 16;   // T==1 keeps decode kernels
                                               // but still checkpoints (the
                                               // overlapped row-0 pass).
    auto proj = [&](const sycl::half* X, const sycl::half* W, sycl::half* Y,
                    uint32_t K, uint32_t N) {
        if (T == 1) { gemv_fp16(q, X, W, Y, K, N); return; }
        if (sv) {
            gemv_fp16_rows(q, X, K, W, Y, N, K, N, T);
            return;
        }
        if (use_onednn) { gemm_fp16_onednn(q, X, W, Y, T, N, K); return; }
        gemm_fp16(q, X, W, gemm_c_, T, N, K);
        cast_fp32_to_fp16(q, gemm_c_, Y, uint64_t(T) * N);
    };
    // Dense-Q8 projection dispatch: T=1 decode leaf, T<=16 the row-exact
    // batched int-dot (per-row bit-identical to the T=1 leaf — the sv
    // lossless contract), T>16 dequant-once-to-scratch + GEMM so the weight
    // streams once per chunk instead of ceil(T/16) times (the pp
    // 143 -> 123 regression when dense-Q8 first defaulted on).
    auto q8_proj = [&](const sycl::half* X, const Qwen4ExpLayer::Q8W& Wq,
                       sycl::half* Y, uint32_t K, uint32_t N) {
        if (T == 1) {
            if (dense_a16()) { gemv_q8_0_soa_f16_g(q, X, Wq.qs, Wq.d, Y, K, N); return; }
            quantize_q8_1(q, X, act_q8_, K);
            gemv_q8_0_soa_q8_g_sel(q, act_q8_, Wq.qs, Wq.d, Y, K, N);
        } else if (T <= 16) {
            if (dense_a16()) { gemv_q8_0_soa_f16_rows(q, X, Wq.qs, Wq.d, Y, K, N, T); return; }
            quantize_q8_1(q, X, act_q8T_, T * K);
            gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, Wq.qs, Wq.d, Y, K, N, T);
        } else {
            // T>16 prefill: oneDNN s8 weight-decompression GEMM reads the
            // int8 SoA plane IN PLACE against the KB-major dt scale plane —
            // per-shape 4.4-7.6x over the dequant-scratch route in the
            // 2026-08-27 bench (jit:gemm:any, rel-L2 <= 1.1e-5) BUT
            // bit-NONDETERMINISTIC run-to-run (k-slice atomics; bisected:
            // chunk-512 PPL NLL swung +-0.5% through this path) and e2e pp
            // NEUTRAL (the won GPU ms sat inside the host/upload gap). The
            // scorer instruments and run2 bit-eq demand deterministic
            // prefill, so it is OPT-IN (IE_Q4E_DNN_PREFILL=1) until a
            // deterministic s8 GEMM replaces it; default = dequant-once
            // scratch + gemm_fp16 (deterministic).
            // P4 B49: the same in-place read with an fp16 result (gemm_nt_s8_f16_onednn, deterministic attribute on,
            // no fp32 scratch + cast), on by default: the matmul is ~4x the in-house gemm_fp16's rate and the
            // dequant pass goes away. IE_Q4E_S8_PREFILL=0 = the dequant-once route below.
            static const bool s8_pre = [] {
                const char* e = std::getenv("IE_Q4E_S8_PREFILL");
                return !(e && *e && std::atoi(e) == 0);
            }();
            if (s8_pre && Wq.dt && onednn_available()) {
                sycl::event ev8;
                if (gemm_nt_s8_f16_onednn(q, X, Wq.qs, reinterpret_cast<const sycl::half*>(Wq.dt), Y, T, N, K, 32, &ev8))
                    return;
            }
            static const bool dnn_pre =
                std::getenv("IE_Q4E_DNN_PREFILL") != nullptr;
            sycl::event ev;
            if (dnn_pre && Wq.dt && onednn_available() &&
                gemm_nt_s8_onednn(q, X, Wq.qs,
                                  reinterpret_cast<const sycl::half*>(Wq.dt),
                                  gemm_c_, T, N, K, 32, {}, &ev)) {
                cast_fp32_to_fp16(q, gemm_c_, Y, uint64_t(T) * N);
                return;
            }
            dequant_q8_soa_f16(q, Wq.qs, Wq.d, dq_ws_, K, N);
            gemm_fp16(q, X, dq_ws_, gemm_c_, T, N, K);
            cast_fp32_to_fp16(q, gemm_c_, Y, uint64_t(T) * N);
        }
    };
    // Resolve one expert's cache slot; submits miss uploads (LRU eviction).
    // The upload queue is a parameter so the prefill wave loop can land
    // refills on copyq_ (overlapped with compute); decode/verify stay on q.
    ECache& ec = ecache_[L];
    const uint64_t ec_since = ecache_clock_;   // (IE_Q4E_ECACHE_SLRU: the slots stamped after this are this forward's)
    trace_mark(L, T);
    // (IE_Q4E_HITS_FIRST: with `defer_fills` set, a miss's copies are not submitted at its resolve but listed, and the caller
    // submits them through fill_slot once the job table and the cached experts' kernels are in the queue)
    std::vector<std::pair<uint32_t, uint32_t>>* defer_fills = nullptr;   // (expert, slot)
    auto fill_slot = [&](sycl::queue& uq, uint32_t e, uint32_t v) {
            uint8_t* dst = static_cast<uint8_t*>(ec.base) + uint64_t(v) * ec.slot_bytes;
            auto srcp = [&](const Qwen4ExpLayer::BankView& bv) {
                return bv.raw ? bv.raw + uint64_t(e) * bv.slice_bytes
                              : reinterpret_cast<const uint8_t*>(bv.f16) +
                                    uint64_t(e) * bv.slice_bytes;
            };
            struct FillT {   // IE_Q4E_FWD_STATS: the host's time inside this fill's submissions
                double* acc; std::chrono::steady_clock::time_point t0;
                ~FillT() { if (acc) *acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
            } fill_t{(fwd_stats_on_ || prefill_stats_on_) ? &t_fill_host : nullptr, std::chrono::steady_clock::now()};
            if (up_entry_bytes_) {   // 2026-11-02: through the pinned ring (the header note), one DMA a slot
                uint8_t* st = up_ring_[up_next_];
                sycl::event& ev = up_ev_[up_next_];
                up_next_ = (up_next_ + 1) % up_ring_.size();
                ev.wait();   // the DMA that last read this entry (long done with 32 entries ahead of it)
                std::memcpy(st + ec.gate_off, srcp(w.gate_bv), w.gate_bv.slice_bytes);
                std::memcpy(st + ec.up_off,   srcp(w.up_bv),   w.up_bv.slice_bytes);
                std::memcpy(st + ec.down_off, srcp(w.down_bv), w.down_bv.slice_bytes);
                ev = uq.memcpy(dst, st, ec.slot_bytes);
            } else {   // the direct copies (IE_Q4E_PINNED_UPLOADS=0, or no ring)
                uq.memcpy(dst + ec.gate_off, srcp(w.gate_bv), w.gate_bv.slice_bytes);
                uq.memcpy(dst + ec.up_off,   srcp(w.up_bv),   w.up_bv.slice_bytes);
                uq.memcpy(dst + ec.down_off, srcp(w.down_bv), w.down_bv.slice_bytes);
            }
    };
    auto ensure_slot_on = [&](sycl::queue& uq, uint32_t e) -> uint8_t* {
        int32_t sl = ec.slot_of[e];
        trace_pick(L, e);
        if (sl >= 0) { ++ecache_hits; ecache_use(ec, uint32_t(sl)); } else ++ecache_misses;
        if (sl < 0) {
            const uint32_t v = ecache_victim(ec, ec_since);
            if (ec.expert_in[v] >= 0) { ec.slot_of[ec.expert_in[v]] = -1; ++ecache_evictions; }
            ec.expert_in[v] = int32_t(e);
            ec.slot_of[e]   = int16_t(v);
            sl = int32_t(v);
            if (defer_fills) defer_fills->emplace_back(e, v); else fill_slot(uq, e, v);
        }
        ec.last_use[uint32_t(sl)] = ++ecache_clock_;
        if (uint32_t(sl) < pf_pin_mask_.size() && pf_pin_mask_[uint32_t(sl)]) ec.last_use[uint32_t(sl)] = UINT64_MAX - 1;
        if (!expert_pin_.empty() && expert_pin_[uint64_t(L) * cfg_.n_experts + e]) ec.last_use[uint32_t(sl)] = UINT64_MAX - 2;   // the pin set
        return static_cast<uint8_t*>(ec.base) + uint64_t(sl) * ec.slot_bytes;
    };
    auto ensure_slot = [&](uint32_t e) -> uint8_t* {
        return ensure_slot_on(q, e);
    };
    // ---- small-T expert-major MoE: decode T=1 + spec-verify T<=16 ---------
    // THE dpas migration (2026-08-27, handoff queue #2): decode and verify
    // share ONE expert-major grouped path over the prefill-certified dpas
    // tile kernels. Per-row math is row-position-independent (bvs gates it:
    // batched T=N must bit-match N x T=1), and the fp32 accumulation adds
    // each row's picks in k order (cells built k-major) — the decode chain.
    // BOTH users run this or BOTH revert (IE_Q4E_MOE_SFORM=1): flipping one
    // alone would break the verify==decode lossless contract. Expert-major
    // tiles also read each hit expert's slices ONCE (T=4: ~40 picks share
    // ~27 experts = ~1.5x less weight traffic than the pick-major s-form),
    // and this box's ie-q4k-bench has the kernels at 2.4x (gate/up dual)
    // and 3.9x (q5_1 down) over the s-form/pick tiles.
    // tk2[vt] = the row's routed (expert, weight) picks, k-ascending.
    // acc_out [T2, H] fp32 is OVERWRITTEN by the ordered reduce.
    auto small_moe = [&](uint32_t T2,
                         const std::vector<std::vector<std::pair<uint32_t, float>>>& tk2,
                         float* acc_out) {
        const uint32_t NU = cfg_.n_experts_used;
        const bool gate_raw = w.gate_bv.raw != nullptr && !w.gate_bv.kq;   // raw Q4_K: the int-dot tiles
        const bool gate_kq  = w.gate_bv.kq;                                 // raw Q8_0 / Q5_K / Q6_K: the A16 bank tiles
        const bool down_raw = w.down_bv.raw != nullptr && !w.down_bv.kq;   // raw Q5_1
        const bool down_kq  = w.down_bv.kq;
        // Flatten picks and order expert-major (stable -> (vt,k) within e).
        struct SPick { uint32_t e, vt, k; float wgt; };
        std::vector<SPick> sp;
        sp.reserve(uint64_t(T2) * NU);
        for (uint32_t vt = 0; vt < T2; ++vt)
            for (uint32_t k = 0; k < uint32_t(tk2[vt].size()); ++k)
                sp.push_back({tk2[vt][k].first, vt, k, tk2[vt][k].second});
        std::stable_sort(sp.begin(), sp.end(),
                         [](const SPick& a, const SPick& b) { return a.e < b.e; });
        const uint32_t P = uint32_t(sp.size());
        // Compact rows c = expert-major position; tables:
        //   h_tok_idx_[c]           = vt   (activation gather source row)
        //   h_cells_[vt*NU + k]     = c    (k-ordered reduce indirection)
        //   h_cells_[T2*NU + vt]    = nk   (per-row pick count)
        //   h_tok_w_[vt*NU + k]     = wgt
        //   h_tiles_[j]             = {c0, n_e, slot, c0} per distinct expert
        uint32_t J = 0;
        for (uint32_t c = 0; c < P; ) {
            uint32_t c2 = c;
            while (c2 < P && sp[c2].e == sp[c].e) ++c2;
            const int32_t si = int32_t(
                (ensure_slot(sp[c].e) - static_cast<uint8_t*>(ec.base)) /
                ec.slot_bytes);
            h_tiles_[4u * J + 0] = int32_t(c);
            h_tiles_[4u * J + 1] = int32_t(c2 - c);
            h_tiles_[4u * J + 2] = si;
            h_tiles_[4u * J + 3] = int32_t(c);
            ++J;
            c = c2;
        }
        for (uint32_t c = 0; c < P; ++c) {
            h_tok_idx_[c] = int32_t(sp[c].vt);
            h_cells_[uint64_t(sp[c].vt) * NU + sp[c].k] = int32_t(c);
            h_tok_w_[uint64_t(sp[c].vt) * NU + sp[c].k] = sp[c].wgt;
        }
        for (uint32_t vt = 0; vt < T2; ++vt)
            h_cells_[uint64_t(T2) * NU + vt] = int32_t(tk2[vt].size());
        q.memcpy(moe_tok_idx_, h_tok_idx_, P * sizeof(int32_t));
        q.memcpy(moe_tok_w_, h_tok_w_,
                 uint64_t(T2) * NU * sizeof(float));
        q.memcpy(moe_tiles_, h_tiles_.data(), 4u * J * sizeof(int32_t));
        q.memcpy(moe_cells_, h_cells_.data(),
                 (uint64_t(T2) * NU + T2) * sizeof(int32_t));
        // Kernel family: s-form tiles by default (same weight-dedup, and
        // the s-form lattice is the fast one at 1-4-row tiles — the dpas
        // family was FALSIFIED here, kept for A/B via IE_Q4E_MOE_DPAS=1).
        static const bool moe_dpas_k =
            std::getenv("IE_Q4E_MOE_DPAS") != nullptr;
        if (gate_raw) {
            quantize_q8_1s(q, mixed_, act_q8sT_, T2 * H);
            const uint32_t q8srow = (H / 32) * uint32_t(sizeof(block_q8_1s));
            gather_bytes_rows(q, static_cast<const uint8_t*>(act_q8sT_),
                              static_cast<uint8_t*>(xg_q8s_), moe_tok_idx_,
                              P, q8srow);
            if (moe_dpas_k)
                gemv_q4_K_q8d_grouped_tiles(q, xg_q8s_,
                    static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                    ec.gate_off, ec.up_off, moe_tiles_,
                    moe_gT_, moe_uT_, H, EF, J);
            else
                gemv_q4_K_q8s_grouped_tiles(q, xg_q8s_,
                    static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                    ec.gate_off, ec.up_off, moe_tiles_,
                    moe_gT_, moe_uT_, H, EF, J);
        } else if (gate_kq && q4e_kq_intdot() && qwen4_bank_has_q8dot(w.gate_bv.kind)) {
            // raw Q5_K / Q6_K gate/up banks through the int-dot A8 tiles (IE_Q4E_KQ_INTDOT=1): the Q4_K path's rows
            quantize_q8_1s(q, mixed_, act_q8sT_, T2 * H);
            const uint32_t q8srow = (H / 32) * uint32_t(sizeof(block_q8_1s));
            gather_bytes_rows(q, static_cast<const uint8_t*>(act_q8sT_),
                              static_cast<uint8_t*>(xg_q8s_), moe_tok_idx_,
                              P, q8srow);
            qwen4_bank_gemv_grouped_tiles_q8s(q, w.gate_bv.kind, xg_q8s_,
                static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                ec.gate_off, ec.up_off, moe_tiles_, moe_gT_, moe_uT_, H, EF, J);
        } else {
            gather_bytes_rows(q, reinterpret_cast<const uint8_t*>(mixed_),
                              reinterpret_cast<uint8_t*>(xg16_),
                              moe_tok_idx_, P, H * 2);
            if (gate_kq)
                qwen4_bank_gemv_grouped_tiles(q, w.gate_bv.kind, xg16_,
                    static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                    ec.gate_off, ec.up_off, moe_tiles_, moe_gT_, moe_uT_, H, EF, J, 2);
            else
                gemm_f16_grouped_tiles(q, xg16_,
                    static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                    ec.gate_off, ec.up_off, moe_tiles_,
                    moe_gT_, moe_uT_, H, EF, J, 2);
        }
        swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(P) * EF);
        if (down_raw && moe_dpas_k) {
            q51_block_rowsums(q, moe_hT_, P, EF, moe_rsum_);
            gemv_q5_1_f16d_grouped_tiles(q, moe_hT_,
                static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                ec.down_off, moe_tiles_, moe_yT_, moe_rsum_, EF, H, J);
        } else if (down_raw) {
            gemv_q5_1_grouped_tiles(q, moe_hT_,
                static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                ec.down_off, moe_tiles_, moe_yT_, EF, H, J);
        } else if (down_kq && q4e_kq_dpas_down(w.down_bv.kind)) {
            // raw Q8_0 down bank through the exact-int f16-DPAS down tiles (IE_Q4E_KQ_DPAS_DOWN=1)
            qwen4_bank_gemv_grouped_tiles_down_f16d(q, w.down_bv.kind, moe_hT_,
                static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                ec.down_off, moe_tiles_, moe_yT_, EF, H, J);
        } else if (down_kq) {
            qwen4_bank_gemv_grouped_tiles(q, w.down_bv.kind, moe_hT_,
                static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                ec.down_off, 0, moe_tiles_, moe_yT_, nullptr, EF, H, J, 1);
        } else {
            gemm_f16_grouped_tiles(q, moe_hT_,
                static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                ec.down_off, 0, moe_tiles_, moe_yT_, nullptr, EF, H, J, 1);
        }
        {   // Ordered reduce: each row's picks in k order via the cells
            // indirection — the decode body's exact fp32 add chain.
            const int32_t* cells = moe_cells_;
            const int32_t* cnt = moe_cells_ + uint64_t(T2) * NU;
            const float* wtab = moe_tok_w_;
            const sycl::half* ys = moe_yT_;
            float* acc = acc_out;
            const uint32_t NU_ = NU, H_ = H;
            q.parallel_for(sycl::range<1>(uint64_t(T2) * H), [=](sycl::id<1> i) {
                const uint32_t vt = uint32_t(i / H_);
                const uint32_t hh = uint32_t(i % H_);
                float a = 0.f;
                const int32_t nk = cnt[vt];
                for (int32_t k = 0; k < nk; ++k) {
                    const uint32_t c = uint32_t(cells[uint64_t(vt) * NU_ + uint32_t(k)]);
                    a += wtab[uint64_t(vt) * NU_ + uint32_t(k)] *
                         float(ys[uint64_t(c) * H_ + hh]);
                }
                acc[i] = a;
            });
        }
    };

        // ---- PLE (runs FIRST in its block, reading/writing the wide state) --
        if (cfg_.is_ple_layer(L)) {
            PleHashConsts pc{};
            for (int i = 0; i < 3; ++i) pc.M[i] = cfg_.ple_layer_multipliers[i];
            for (int h = 0; h < 16; ++h) { pc.V[h] = cfg_.ple_head_vocab_sizes[h];
                                           pc.O[h] = cfg_.ple_head_offsets[h]; }
            pc.eos = cfg_.ple_eos_token;
            std::vector<uint64_t> rows(uint64_t(T) * 16);
            if (sv && vck_cap_ >= T) {
                // Per-row hash (documented chunk-identical) so the history
                // AFTER each verify row is checkpointed for commit_verify.
                for (uint32_t s = 0; s < T; ++s) {
                    qwen4_ple_hash(pc, tokens_host + s, 1, ple_hist_,
                                   rows.data() + uint64_t(s) * 16);
                    vck_ple_hist_[vck_base_ + s] = ple_hist_;
                }
            } else {
                qwen4_ple_hash(pc, tokens_host, T, ple_hist_, rows.data());
            }
            std::vector<float> E(uint64_t(T) * kPleD);
            if (auto e = qwen4_ple_gather(ple_table->data, ple_dt, rows.data(), T, E.data()); !e.empty()) { block_err_ = e; return; }
            std::vector<sycl::half> E16(E.size());
            for (size_t i = 0; i < E.size(); ++i) E16[i] = sycl::half(E[i]);
            q.memcpy(e16_, E16.data(), E16.size() * 2).wait();
            proj(e16_, w.ple_key, ple_key_out_, kPleD, D);
            proj(e16_, w.ple_value, ple_v_out_, kPleD, H);
            qwen4_ple_layer(q, ple_key_out_, ple_v_out_, wide_,
                            w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv,
                            w.ple_conv, ple_conv_state_,
                            ple_ws_, T, eps, {}, cfg_.hidden);
            if (sv && vck_ple_conv_ && vck_cap_ >= T) {
                // Per-position conv-state snapshot: the state after row s is
                // a pure index remap of (u, pre-chunk state_in), both still
                // live in ple_ws_ — same remap the layer's own state-update
                // kernel applies for the LAST position (qwen4_ple.cpp:194).
                const float* u  = ple_ws_;
                const float* si = ple_ws_ + uint64_t(T) * q4e_ple_si(cfg_) * 2 +
                                  uint64_t(T) * kPleStreams;
                float* ck = vck_ple_conv_ +
                    uint64_t(vck_base_) * kPleStateRows * q4e_ple_si(cfg_);
                constexpr uint32_t SR = kPleStateRows;
                const uint32_t PS = uint32_t(q4e_ple_si(cfg_));
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::range<3>(T, SR, PS), [=](sycl::id<3> id) {
                        const uint32_t s = uint32_t(id[0]);
                        const uint32_t r = uint32_t(id[1]);
                        const uint32_t c = uint32_t(id[2]);
                        const int32_t p = int32_t(s) - int32_t(SR - 1) + int32_t(r);
                        const float v = (p >= 0)
                            ? u[uint64_t(uint32_t(p)) * PS + c]
                            : si[uint64_t(uint32_t(p + int32_t(SR))) * PS + c];
                        ck[(uint64_t(s) * SR + r) * PS + c] = v;
                    });
                });
            }
        }

        pf(Q4ePfProf::kPle);
        // Spec-verify rows (sv, 5..16 rows): the HC mix in <= 4-row chunks. qwen4_hc_mix_v2 runs the v3 grid at T <= 4 -- what
        // the T == 1 decode step runs -- and the v2 grid above, and the two reassociate the fp32 sums differently, so a verify
        // batch of 5+ rows was not bit-identical to the T = 1 chain (known_bugs 48: ie-qwen4exp-bvs -n 8 -v diverged at row 0
        // while -n 4, the production shape at K = 3, is bit-identical on every row; found 2026-11-07 by dumping the block
        // outputs: layer 0's row 0 exact, the layer-1 mixer first to differ = the wide state through inj_). forward_rows
        // chunks the same way. (2026-11-07)
        auto hc_mix_sv = [&](const float* norm, const sycl::half* down, const sycl::half* up, const float* inject) {
            const uint32_t Dw = cfg_.hc_count * H, R = cfg_.hc_low_rank;
            for (uint32_t r0 = 0; r0 < T; r0 += 4)
                qwen4_hc_mix_v2(q, wide_ + uint64_t(r0) * Dw, norm, down, up, inject, xn_ws_ + uint64_t(r0) * Dw,
                                lo_ws_ + uint64_t(r0) * R, mixed_ + uint64_t(r0) * H, inj_ + uint64_t(r0) * cfg_.hc_count,
                                std::min(4u, T - r0), H, cfg_.hc_count, R, eps, {}, hc8_for(down));
        };
        auto hc_mix_sv_xn = [&](const sycl::half* down, const sycl::half* up, const float* inject) {   // on a pre-normed xn_ws_
            const uint32_t Dw = cfg_.hc_count * H, R = cfg_.hc_low_rank;
            for (uint32_t r0 = 0; r0 < T; r0 += 4)
                qwen4_hc_mix_v2_xn(q, xn_ws_ + uint64_t(r0) * Dw, down, up, inject, lo_ws_ + uint64_t(r0) * R,
                                   mixed_ + uint64_t(r0) * H, inj_ + uint64_t(r0) * cfg_.hc_count,
                                   std::min(4u, T - r0), H, cfg_.hc_count, R, {}, hc8_for(down));
        };
        // The previous block's combine+norm may have left this block's attention-site normed state in xn_ws_
        const bool attn_xn = hc_xn_layer_ == L && hc_xn_T_ == T && !cap;
        hc_xn_layer_ = UINT32_MAX;
        // ---- attn site: HC mix -> token mixer -> HC combine ----------------
        // T > 16 routes the low-rank projections through gemm_fp16 (see
        // qwen4_hc_mix_prefill) — v2 re-streamed both weight mats per token
        // (40% of prefill GPU busy). Decode/verify stay on v2 (lossless).
        if (T > 16 && hc_prefill_gemm() && w.hc_attn_down_t)
            qwen4_hc_mix_prefill(q, wide_, w.hc_attn_norm, w.hc_attn_down_t,
                     w.hc_attn_up_t, w.hc_attn_inject, xn_ws_, hc_x16_,
                     hc_lo16_, gemm_c_, mixed_, inj_,
                     T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
        else if (attn_xn && sv && T > 4)
            hc_mix_sv_xn(w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject);
        else if (attn_xn)
            qwen4_hc_mix_v2_xn(q, xn_ws_, w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject, lo_ws_, mixed_, inj_,
                               T, H, cfg_.hc_count, cfg_.hc_low_rank, {}, hc8_for(w.hc_attn_down));
        else if (sv && T > 4)
            hc_mix_sv(w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject);
        else
            qwen4_hc_mix_v2(q, wide_, w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up,
                     w.hc_attn_inject, xn_ws_, lo_ws_, mixed_, inj_,
                     T, H, cfg_.hc_count, cfg_.hc_low_rank, eps, {}, hc8_for(w.hc_attn_down));
        if (cap) grab(cap->mixed_attn, mixed_);
        pf(Q4ePfProf::kHc);
        {   // IE_Q4E_SEL_CHECK=1 (P4 B49 diagnostic): the first chunk's attn-site input per layer -- NaN count and the
            // largest finite magnitude, to see where values blow up
            static const bool mix_check = std::getenv("IE_Q4E_SEL_CHECK") != nullptr;
            if (mix_check && T > 16 && start_pos == 0) {
                q.wait();
                std::vector<sycl::half> hb(uint64_t(T) * H);
                q.memcpy(hb.data(), mixed_, hb.size() * sizeof(sycl::half)).wait();
                uint64_t nan = 0; float mx = 0.f; uint64_t first = UINT64_MAX, at = 0;
                for (uint64_t i = 0; i < hb.size(); ++i) {
                    const float v = float(hb[i]);
                    if (!(v == v) || v > 65504.f || v < -65504.f) { ++nan; if (first == UINT64_MAX) first = i; }
                    else if (std::fabs(v) > mx) { mx = std::fabs(v); at = i; }
                }
                std::fprintf(stderr, "[q4e mix-check] layer %u (%s): %llu non-finite, largest finite %.2f at row %llu%s\n", L,
                             lin_idx_[L] >= 0 ? "DeltaNet" : "attention", (unsigned long long)nan, double(mx),
                             (unsigned long long)(at / H),
                             first == UINT64_MAX ? "" : (", first non-finite at row " + std::to_string(first / H)).c_str());
            }
        }

        if (lin_idx_[L] >= 0) {
            // Gated DeltaNet — the qwen35 chain, sigmoid output gate.
            static const bool use_q8 = qwen4exp_dense_q8();
            if (use_q8 && w.qkv_q8.qs) {
                if (dense_a16() && T <= 16) {
                    gemv_q8_0_soa_f16_rows(q, mixed_, w.qkv_q8.qs, w.qkv_q8.d,
                                           dn_qkv_, H, CC, T);
                } else if (T == 1) {
                    quantize_q8_1(q, mixed_, act_q8_, H);
                    gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.qkv_q8.qs, w.qkv_q8.d,
                                           dn_qkv_, H, CC);
                } else if (T <= 16) {
                    quantize_q8_1(q, mixed_, act_q8T_, T * H);
                    // T_MAX=16 accumulators in the batched kernel — chunk
                    // (the gemv_q4_K_q8_batched lesson; T=512 DEVICE_LOST
                    // 2026-08-27 when this env path first ran at chunk size).
                    for (uint32_t t0 = 0; t0 < T; t0 += 16) {
                        const uint32_t tn = std::min(16u, T - t0);
                        gemv_q8_0_soa_q8_batched_sel(q,
                            static_cast<const uint8_t*>(act_q8T_) +
                                uint64_t(t0) * (H / 32) * sizeof(block_q8_1x),
                            w.qkv_q8.qs, w.qkv_q8.d,
                            dn_qkv_ + uint64_t(t0) * CC, H, CC, tn);
                    }
                } else {
                    q8_proj(mixed_, w.qkv_q8, dn_qkv_, H, CC);
                }
            } else {
                proj(mixed_, w.attn_qkv, dn_qkv_, H, CC);
            }
            sycl::half* cst = dn_.conv_state_ptr() +
                uint64_t(lin_idx_[L]) * dn_.conv_elems_per_layer();
            if (sv && vck_dn_conv_ && vck_cap_ >= T) {
                // Per-position conv-state snapshot BEFORE the in-place conv:
                // the state after row s is an index remap of (pre-state,
                // dn_qkv_) — byte-identical to what per-step T=1 convs would
                // leave (the qwen35_split.cpp verify snapshot, ported).
                const uint32_t km1 = cfg_.ssm_conv_kernel - 1;
                const uint32_t ch  = CC;
                const sycl::half* xin = dn_qkv_;
                const sycl::half* pst = cst;
                const uint64_t ce = dn_.conv_elems_per_layer();
                const uint64_t ck_step =
                    uint64_t(dn_.config().n_layers_linear) * ce;
                sycl::half* ck_base = vck_dn_conv_ + vck_base_ * ck_step +
                                      uint64_t(lin_idx_[L]) * ce;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::range<3>(T, km1, ch), [=](sycl::id<3> id) {
                        const uint32_t s = uint32_t(id[0]);
                        const uint32_t p = uint32_t(id[1]);
                        const uint32_t c = uint32_t(id[2]);
                        const int32_t i = int32_t(s) - int32_t(km1 - 1) + int32_t(p);
                        const sycl::half v = (i >= 0)
                            ? xin[uint64_t(uint32_t(i)) * ch + c]
                            : pst[uint64_t(uint32_t(i + int32_t(km1))) * ch + c];
                        ck_base[uint64_t(s) * ck_step + uint64_t(p) * ch + c] = v;
                    });
                });
            }
            pf(Q4ePfProf::kProj);
            depthwise_conv1d_causal(q, dn_qkv_, w.ssm_conv, cst, dn_conv_,
                                    T, CC, cfg_.ssm_conv_kernel);
            cast_qkv_split_fp16_to_fp32(q, dn_conv_, dn_qpre_, dn_kpre_, dn_vpre_,
                                        T, KW, SI);
            l2_norm_scale(q, dn_qpre_, dn_qpre_, T * SKH, SHD, qscale, 1e-6f);
            l2_norm_scale(q, dn_kpre_, dn_kpre_, T * SKH, SHD, 1.0f, 1e-6f);
            repeat_interleave_heads(q, dn_qpre_, dn_qrep_, T, SKH, SHD, SVH / SKH);
            repeat_interleave_heads(q, dn_kpre_, dn_krep_, T, SKH, SHD, SVH / SKH);
            gemv_fp16_rows_dual(q, mixed_, H, w.ssm_alpha, dn_ab64_,
                                w.ssm_beta, dn_ab64_ + 64, 128, H, 64, T);
            extract_cols(q, dn_ab64_, dn_a48_, T, SVH, 128);
            extract_cols(q, dn_ab64_ + 64, dn_b48_, T, SVH, 128);
            compute_g_beta_h16(q, dn_a48_, dn_b48_, w.ssm_a, w.ssm_dt,
                               dn_g_, dn_beta_, T, SVH);
            float* st = dn_.state_ptr() +
                uint64_t(lin_idx_[L]) * dn_.state_elems_per_layer();
            pf(Q4ePfProf::kDnOther);
            if (sv && vck_dn_state_ && vck_cap_ >= T) {
                const uint64_t se = dn_.state_elems_per_layer();
                const uint64_t se_step =
                    uint64_t(dn_.config().n_layers_linear) * se;
                deltanet_recurrence_ckpt(q, dn_qrep_, dn_krep_, dn_vpre_,
                    dn_g_, dn_beta_, st, dn_out_,
                    vck_dn_state_ + vck_base_ * se_step +
                        uint64_t(lin_idx_[L]) * se,
                    se_step, T, SVH, SHD, SHD);
            } else if (T >= 32 && SHD == 128 && q4e_dn_scan_on()) {   // P4 B49: the state in registers, no barriers
                deltanet_scan_prefill(q, dn_qrep_, dn_krep_, dn_vpre_, dn_g_, dn_beta_, st, dn_out_, T, SVH);
            } else {
                deltanet_recurrence(q, dn_qrep_, dn_krep_, dn_vpre_, dn_g_, dn_beta_,
                                    st, dn_out_, 1, T, SVH, SHD, SHD);
            }
            pf(Q4ePfProf::kDnScan);
            if (use_q8 && w.gate_q8.qs) {   // reuses the activation quantized for qkv
                if (dense_a16() && T <= 16)
                    gemv_q8_0_soa_f16_rows(q, mixed_, w.gate_q8.qs, w.gate_q8.d,
                                           dn_z_, H, SI, T);
                else if (T == 1)
                    gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.gate_q8.qs, w.gate_q8.d,
                                           dn_z_, H, SI);
                else if (T <= 16)
                    for (uint32_t t0 = 0; t0 < T; t0 += 16)
                        gemv_q8_0_soa_q8_batched_sel(q,
                            static_cast<const uint8_t*>(act_q8T_) +
                                uint64_t(t0) * (H / 32) * sizeof(block_q8_1x),
                            w.gate_q8.qs, w.gate_q8.d,
                            dn_z_ + uint64_t(t0) * SI, H, SI,
                            std::min(16u, T - t0));
                else
                    q8_proj(mixed_, w.gate_q8, dn_z_, H, SI);
            } else {
                proj(mixed_, w.attn_gate, dn_z_, H, SI);
            }
            pf(Q4ePfProf::kProj);
            gated_rms_norm(q, dn_out_, dn_z_, w.ssm_norm, dn_gn_,
                           T * SVH, SHD, eps, /*sigmoid_gate=*/true);
            pf(Q4ePfProf::kDnOther);
            if (use_q8 && w.out_q8.qs) {
                if (dense_a16() && T <= 16) {
                    gemv_q8_0_soa_f16_rows(q, dn_gn_, w.out_q8.qs, w.out_q8.d,
                                           blockout_, SI, H, T);
                } else if (T == 1) {
                    quantize_q8_1(q, dn_gn_, act_q8_, SI);
                    gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.out_q8.qs, w.out_q8.d,
                                           blockout_, SI, H);
                } else if (T <= 16) {
                    quantize_q8_1(q, dn_gn_, act_q8T_, T * SI);
                    for (uint32_t t0 = 0; t0 < T; t0 += 16)
                        gemv_q8_0_soa_q8_batched_sel(q,
                            static_cast<const uint8_t*>(act_q8T_) +
                                uint64_t(t0) * (SI / 32) * sizeof(block_q8_1x),
                            w.out_q8.qs, w.out_q8.d,
                            blockout_ + uint64_t(t0) * H, SI, H,
                            std::min(16u, T - t0));
                } else {
                    q8_proj(dn_gn_, w.out_q8, blockout_, SI, H);
                }
            } else {
                proj(dn_gn_, w.ssm_out, blockout_, SI, H);
            }
            pf(Q4ePfProf::kProj);
        } else {
            // Full attention, gate fused in attn_q; dense == QSA in this regime.
            if (w.q_q8.qs) q8_proj(mixed_, w.q_q8, qg_, H, NQ * 2);
            else           proj(mixed_, w.attn_q, qg_, H, NQ * 2);
            proj(mixed_, w.attn_k, ak_, H, NKV);
            proj(mixed_, w.attn_v, av_, H, NKV);
            pf(Q4ePfProf::kProj);
            split_q_gate_per_head(q, qg_, aq_, agate_, T, cfg_.n_q_heads, HD);
            rms_norm_f32w(q, aq_, w.attn_q_norm, aq_, T * cfg_.n_q_heads, HD, eps);
            rms_norm_f32w(q, ak_, w.attn_k_norm, ak_, T * cfg_.n_kv_heads, HD, eps);
            if (mrope_n_) {   // vision: 3-stream interleaved M-RoPE (bit-eq to
                              // rope_partial when the streams are equal)
                rope_imrope3(q, aq_, d_pos3_, aq_, T, cfg_.n_q_heads, HD,
                             cfg_.rope_dim, cfg_.rope_theta);
                rope_imrope3(q, ak_, d_pos3_, ak_, T, cfg_.n_kv_heads, HD,
                             cfg_.rope_dim, cfg_.rope_theta);
            } else {
                rope_partial(q, aq_, d_pos_, aq_, T, cfg_.n_q_heads, HD,
                             cfg_.rope_dim, cfg_.rope_theta);
                rope_partial(q, ak_, d_pos_, ak_, T, cfg_.n_kv_heads, HD,
                             cfg_.rope_dim, cfg_.rope_theta);
            }
            const uint32_t li = uint32_t(full_idx_[L]);
            sycl::half* kc = kv_.k_ptr() + per_layer_kv * li;
            sycl::half* vc = kv_.v_ptr() + per_layer_kv * li;
            // Dense == QSA exactly while every query's visible set fits the
            // budget: n_ctx <= top_k + ratio - 1 (2051 on the real file).
            const uint32_t dense_ok = q4e_dense_ok_override() ? q4e_dense_ok_override() :
                cfg_.indexer_top_k ? cfg_.indexer_top_k + 3 : UINT32_MAX;
            // ---- QSA indexer maintenance (every chunk, cheap): raw keys are
            // cached un-normed/un-roped; complete blocks pool ONCE. ----------
            if (cfg_.indexer_top_k) {
                const uint32_t IHD = cfg_.indexer_head_dim;
                const uint32_t IQW = cfg_.indexer_n_heads * IHD;
                proj(mixed_, w.idx_q_proj, idx_q_, H, IQW);
                proj(mixed_, w.idx_k_proj, idx_kraw_, H, IHD);
                rms_norm_f32w(q, idx_q_, w.idx_q_norm, idx_q_,
                              T * cfg_.indexer_n_heads, IHD, eps);
                if (mrope_n_)   // indexer q ropes with the SAME mrope streams as
                                // attention (HF :1416 → :793, one cos/sin table)
                    rope_imrope3(q, idx_q_, d_pos3_, idx_q_, T,
                                 cfg_.indexer_n_heads, IHD, cfg_.rope_dim,
                                 cfg_.rope_theta);
                else
                    rope_partial(q, idx_q_, d_pos_, idx_q_, T,
                                 cfg_.indexer_n_heads, IHD, cfg_.rope_dim,
                                 cfg_.rope_theta);
                q.memcpy(idx_kcache_ + (uint64_t(li) * max_ctx_ + start_pos) * IHD,
                         idx_kraw_, uint64_t(T) * IHD * sizeof(sycl::half));
                const uint32_t nb_tot = (start_pos + T) / 4;
                if (nb_tot > blk_done_[li]) {
                    static const bool m3_keys = [] { const char* v = std::getenv("IE_Q4E_QSA_MROPE_KEYS"); return !(v && *v == '0'); }();
                    if (mrope_n_ && m3_keys) {   // P4 B62: an image in the prompt: the block keys take the M-RoPE streams too
                        const uint32_t b0 = blk_done_[li], nbn = nb_tot - b0;
                        blkpos3_host_.resize(size_t(3) * nbn);
                        for (uint32_t st = 0; st < 3; ++st)
                            for (uint32_t i = 0; i < nbn; ++i) {
                                const uint32_t ap = (b0 + i) * 4;
                                blkpos3_host_[size_t(st) * nbn + i] = ap < mrope_n_ ? mrope3_[size_t(st) * mrope_n_ + ap]
                                                                                    : int32_t(ap) + mrope_delta_;
                            }
                        if (!d_blkpos3_) {   // once, for the whole context's blocks
                            blkpos3_cap_ = size_t(3) * (max_ctx_ / 4 + 1);
                            d_blkpos3_ = static_cast<int32_t*>(alloc_->malloc(blkpos3_cap_ * sizeof(int32_t)));
                            if (d_blkpos3_) owned_.push_back(d_blkpos3_);
                        }
                        if (!d_blkpos3_ || blkpos3_cap_ < size_t(3) * nbn) { block_err_ = "qwen4exp: block-key position table alloc failed"; return; }
                        q.memcpy(d_blkpos3_, blkpos3_host_.data(), blkpos3_host_.size() * sizeof(int32_t)).wait();
                        qsa_pool_norm_rope_m3(q, idx_kcache_ + uint64_t(li) * max_ctx_ * IHD, w.idx_k_norm,
                                              blk_keys_ + uint64_t(li) * (max_ctx_ / 4) * IHD, b0, nbn, d_blkpos3_,
                                              cfg_.rope_theta, eps);
                    } else
                    qsa_pool_norm_rope(q, idx_kcache_ + uint64_t(li) * max_ctx_ * IHD,
                                       w.idx_k_norm,
                                       blk_keys_ + uint64_t(li) * (max_ctx_ / 4) * IHD,
                                       blk_done_[li], nb_tot - blk_done_[li],
                                       cfg_.rope_theta, eps);
                    blk_done_[li] = nb_tot;
                }
            }
            pf(Q4ePfProf::kAttnPrep);
            // P4 B49: the matmul attention for a prefill chunk (not the verify rows), while the chunk's rounded row
            // count fits the workspaces and its context the masked form's bound.
            const bool ag_ok = ag_.s && !sv && T >= 32 && start_pos + T <= ag_maxctx_ &&
                               (T + kAttnGemmRowStep - 1) / kAttnGemmRowStep * kAttnGemmRowStep <= max_chunk_;
            if (start_pos + T <= dense_ok) {
                if (sv)
                    // Spec-verify: LOOP the decode kernel over the T rows —
                    // bit-identical to T sequential T=1 steps (the FA2 tile's
                    // online-softmax accumulation order is NOT; same lesson
                    // as qwen35_split.cpp's verify branch).
                    for (uint32_t t = 0; t < T; ++t)
                        full_attention(q, aq_ + uint64_t(t) * NQ,
                                       ak_ + uint64_t(t) * NKV,
                                       av_ + uint64_t(t) * NKV, kc, vc,
                                       attn_out_ + uint64_t(t) * NQ, 1,
                                       start_pos + t, cfg_.n_q_heads,
                                       cfg_.n_kv_heads, HD, max_ctx_);
                else if (ag_ok)   // P4 B49: two matmuls and a softmax
                    full_attention_prefill_gemm(q, aq_, ak_, av_, kc, vc, attn_out_, T, start_pos,
                                                cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_, ag_);
                else if (T > 1)
                    // hd256 wide-tile FA2 (qwen35-certified argmax-identical);
                    // naive re-reads the whole KV per query row — measured
                    // 63 s for one 1024-chunk at pos 1033.
                    full_attention_fa2_prefill_tile_gemma(
                        q, aq_, ak_, av_, kc, vc, attn_out_, T, start_pos,
                        cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_,
                        /*window=*/0);
                else
                    full_attention(q, aq_, ak_, av_, kc, vc, attn_out_, T,
                                   start_pos, cfg_.n_q_heads, cfg_.n_kv_heads,
                                   HD, max_ctx_);
            } else {
                // Per-token QSA: score visible complete blocks, top-512 by
                // prob (ties -> lower block id, deterministic), expand x4 +
                // always-visible tail, gather, and attend the selected set
                // with the existing kernel (current row appended into the
                // gathered scratch at n_sel).
                // Fully-DEVICE per-token selection chain: score -> radix
                // top-k -> expand(+tail, self incl.) -> gather -> attend.
                // No host round-trips: the host loop only SUBMITS, so long-ctx
                // prefill stays GPU-bound (the v0 host top-k serialized the
                // GPUs at every token — measured as a pegged CPU core and idle
                // GPUs, 2026-08-27).
                kv_.append(q, li, start_pos, T, ak_, av_);
                const uint32_t IQW = cfg_.indexer_n_heads * cfg_.indexer_head_dim;
                const uint32_t kblk = cfg_.indexer_top_k / 4;              // 512
                if (T > 1) {
                    // Chunk-batched selection: 3 launches for the whole chunk
                    // (was 3 x T), bit-identical per token. Gather+attend stay
                    // per token (their scratch is single-token sized; grouping
                    // them is the next lever if the profile still shows QSA).
                    const uint32_t nb_max = (start_pos + T) / 4;
                    qsa_score_batched(q, idx_q_, IQW,
                        blk_keys_ + uint64_t(li) * (max_ctx_ / 4) * cfg_.indexer_head_dim,
                        qsa_scoresT_, max_ctx_ / 4, d_pos_, nb_max, T);
                    ds4_indexer_topk(q, qsa_scoresT_, d_pos_, qsa_blk_selT_,
                                     T, max_ctx_ / 4, kblk, /*compress_rate=*/4);
                    qsa_expand_sel_batched(q, qsa_blk_selT_, kblk, kblk, kblk,
                                           d_pos_, qsa_selT_, qsa_sel_cap_,
                                           qsa_nselT_, T);
                    {   // IE_Q4E_SEL_CHECK=1 (P4 B49 diagnostic): the selection lists read back and checked on the host --
                        // a listed key must be a position at or before its token.
                        static const bool sel_check = std::getenv("IE_Q4E_SEL_CHECK") != nullptr;
                        if (sel_check) {
                            q.wait();
                            std::vector<int32_t> hs(uint64_t(T) * qsa_sel_cap_), hn(T);
                            q.memcpy(hs.data(), qsa_selT_, hs.size() * sizeof(int32_t));
                            q.memcpy(hn.data(), qsa_nselT_, hn.size() * sizeof(int32_t)).wait();
                            uint64_t future = 0, neg = 0, over = 0, toks = 0; int32_t worst = 0; uint32_t first_t = 0;
                            for (uint32_t t = 0; t < T; ++t) {
                                const int32_t p = int32_t(start_pos + t);
                                if (hn[t] < 0 || uint32_t(hn[t]) > qsa_sel_cap_) { ++over; continue; }
                                bool bad = false;
                                for (int32_t j = 0; j < hn[t]; ++j) {
                                    const int32_t c = hs[uint64_t(t) * qsa_sel_cap_ + j];
                                    if (c < 0) { ++neg; bad = true; }
                                    else if (c > p) { ++future; bad = true; if (c - p > worst) worst = c - p; }
                                }
                                if (bad && !toks++) first_t = t;
                            }
                            if (future || neg || over)
                                std::fprintf(stderr, "[q4e sel-check] layer %u chunk at %u (T %u): %llu future keys, %llu negative, "
                                             "%llu bad counts, in %llu tokens (first row %u, furthest +%d)\n", L, start_pos, T,
                                             (unsigned long long)future, (unsigned long long)neg, (unsigned long long)over,
                                             (unsigned long long)toks, first_t, worst);
                        }
                    }
                    if (ag_ok)   // P4 B49: the same selected keys, as a mask over the dense scores
                        full_attention_prefill_gemm_sel(q, aq_, kc, vc, attn_out_, T, start_pos,
                                                        cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_,
                                                        qsa_selT_, qsa_sel_cap_, qsa_nselT_, ag_);
                    else
                    for (uint32_t g0 = 0; g0 < T; g0 += 64) {
                        const uint32_t gT = std::min(64u, T - g0);
                        qsa_attend_fused_grp(q, aq_ + uint64_t(g0) * NQ, kc, vc,
                            qsa_selT_ + uint64_t(g0) * qsa_sel_cap_,
                            qsa_sel_cap_, qsa_nselT_ + g0,
                            attn_out_ + uint64_t(g0) * NQ, qsa_partG_,
                            cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_, gT);
                    }
                } else
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t pos = start_pos + t;
                    const uint32_t n_vis = (pos + 1) / 4;      // complete blocks
                    const bool select = n_vis > kblk;
                    if (select) {
                        qsa_score(q, idx_q_ + uint64_t(t) * IQW,
                                  blk_keys_ + uint64_t(li) * (max_ctx_ / 4) * cfg_.indexer_head_dim,
                                  qsa_scores_, n_vis);
                        ds4_indexer_topk(q, qsa_scores_, d_pos_ + t, qsa_blk_sel_,
                                         1, n_vis, kblk, /*compress_rate=*/4);
                    }
                    qsa_expand_sel(q, select ? qsa_blk_sel_ : nullptr, kblk,
                                   int32_t(pos), qsa_sel_, qsa_nsel_);
                    if (q4e_qsa_fused1()) {
                        // through the selection: the gather was a pure copy (identical values, identical j order), so this
                        // is bit-identical with one launch and a 2 x sel_cap x hd copy fewer
                        qsa_attend_fused_grp(q, aq_ + uint64_t(t) * NQ, kc, vc, qsa_sel_, qsa_sel_cap_, qsa_nsel_,
                                             attn_out_ + uint64_t(t) * NQ, qsa_part_,
                                             cfg_.n_q_heads, cfg_.n_kv_heads, HD, max_ctx_, 1);
                    } else {
                        qsa_gather_n(q, kc, vc, qsa_gk_, qsa_gv_, qsa_sel_, qsa_nsel_,
                                     qsa_sel_cap_, cfg_.n_kv_heads, HD, max_ctx_,
                                     qsa_sel_cap_);
                        qsa_attend_splitk(q, aq_ + uint64_t(t) * NQ, qsa_gk_, qsa_gv_,
                                          qsa_nsel_, attn_out_ + uint64_t(t) * NQ,
                                          qsa_part_,
                                          cfg_.n_q_heads, cfg_.n_kv_heads, HD,
                                          qsa_sel_cap_);
                    }
                }
            }
            kv_.set_length(li, start_pos + T);
            {   // IE_Q4E_SEL_CHECK=1 (P4 B49 diagnostic): NaN / Inf / the largest finite magnitude in the chunk's q, v and
                // attention output
                static const bool out_check = std::getenv("IE_Q4E_SEL_CHECK") != nullptr;
                if (out_check && T > 16) {
                    q.wait();
                    auto scan = [&](const char* what, const sycl::half* dev, uint64_t n, uint32_t row_w) {
                        std::vector<sycl::half> hb(n);
                        q.memcpy(hb.data(), dev, n * sizeof(sycl::half)).wait();
                        uint64_t nan = 0, inf = 0; float mx = 0.f; uint64_t first = UINT64_MAX;
                        for (uint64_t i = 0; i < n; ++i) {
                            const float v = float(hb[i]);
                            if (!(v == v)) { ++nan; if (first == UINT64_MAX) first = i; }
                            else if (v > 65504.f || v < -65504.f) { ++inf; if (first == UINT64_MAX) first = i; }
                            else if (std::fabs(v) > mx) mx = std::fabs(v);
                        }
                        if (nan || inf || mx > 30000.f)
                            std::fprintf(stderr, "[q4e attn-check] layer %u chunk at %u (T %u) %s: %llu NaN, %llu Inf, largest finite %.1f"
                                         "%s\n", L, start_pos, T, what, (unsigned long long)nan, (unsigned long long)inf, double(mx),
                                         first == UINT64_MAX ? "" : (" (first at row " + std::to_string(first / row_w) + ")").c_str());
                    };
                    scan("q", aq_, uint64_t(T) * NQ, NQ);
                    scan("k", ak_, uint64_t(T) * NKV, NKV);
                    scan("v", av_, uint64_t(T) * NKV, NKV);
                    scan("attention out", attn_out_, uint64_t(T) * NQ, NQ);
                }
            }
            pf(Q4ePfProf::kAttn);
            sigmoid_gate(q, attn_out_, agate_, attn_out_, uint64_t(T) * NQ);
            if (w.attnout_q8.qs) q8_proj(attn_out_, w.attnout_q8, blockout_, NQ, H);
            else                 proj(attn_out_, w.attn_output, blockout_, NQ, H);
            pf(Q4ePfProf::kProj);
        }
        if (cap) grab(cap->mixer_out, blockout_);
        {   // Diagnostic: IE_Q4E_DUMP_BLK=<file> appends blockout_ [T,H] f16 per stage
            static const char* dump_blk = std::getenv("IE_Q4E_DUMP_BLK");
            if (dump_blk) {
                q.wait();
                std::vector<sycl::half> hb(uint64_t(T) * H);
                q.memcpy(hb.data(), blockout_, hb.size() * 2).wait();
                if (FILE* f = std::fopen(dump_blk, "ab")) {
                    std::fwrite(hb.data(), 2, hb.size(), f); std::fclose(f);
                }
            }
        }
        // the combine also writes the ffn mix's normed state (one launch, IE_Q4E_HC_CNORM) at the decode / verify shapes
        const bool ffn_xn = q4e_hc_cnorm() && T <= 16 && !cap;
        if (ffn_xn) qwen4_hc_combine_norm(q, wide_, blockout_, inj_, w.hc_ffn_norm, xn_ws_, T, H, cfg_.hc_count, eps);
        else        qwen4_hc_combine(q, wide_, blockout_, inj_, T, H, cfg_.hc_count);
        pf(Q4ePfProf::kHc);

        // ---- ffn site: HC mix -> MoE (+ shared expert) -> HC combine -------
        if (T > 16 && hc_prefill_gemm() && w.hc_ffn_down_t)
            qwen4_hc_mix_prefill(q, wide_, w.hc_ffn_norm, w.hc_ffn_down_t,
                     w.hc_ffn_up_t, w.hc_ffn_inject, xn_ws_, hc_x16_,
                     hc_lo16_, gemm_c_, mixed_, inj_,
                     T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
        else if (ffn_xn && sv && T > 4)
            hc_mix_sv_xn(w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject);
        else if (ffn_xn)
            qwen4_hc_mix_v2_xn(q, xn_ws_, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject, lo_ws_, mixed_, inj_,
                               T, H, cfg_.hc_count, cfg_.hc_low_rank, {}, hc8_for(w.hc_ffn_down));
        else if (sv && T > 4)
            hc_mix_sv(w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject);
        else
            qwen4_hc_mix_v2(q, wide_, w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up,
                     w.hc_ffn_inject, xn_ws_, lo_ws_, mixed_, inj_,
                     T, H, cfg_.hc_count, cfg_.hc_low_rank, eps, {}, hc8_for(w.hc_ffn_down));
        if (cap) grab(cap->mixed_ffn, mixed_);
        pf(Q4ePfProf::kHc);
        // T=1 decode rides the spec-verify grouped MoE body (ONE launch each
        // for gate+up / swiglu / down / reduce instead of ~5 per pick). The
        // verify body is certified row-exact to the per-pick chain (501/501
        // lossless, 2026-08-29); reroute gated by greedy-text A/B: byte-eq
        // output, 19.99 -> 23.82 tok/s, q4k launches 940 -> 47 (2026-08-31).
        // Default ON; IE_Q4E_DECODE_GROUPED=0 restores the per-pick body.
        static const bool decode_grouped = [] {
            const char* v = std::getenv("IE_Q4E_DECODE_GROUPED");
            return !(v && v[0] == '0');
        }();
        const bool dg1 = decode_grouped && T == 1 && !cap;
        if (cfg_.is_dense_ffn()) {
            // ---- dense FFN (2026-11-08): one SwiGLU MLP, no router, no gate (the reference's Qwen4ExpTextMLP); its
            // weights sit in the shared-expert slots (the loader's note). q8_proj takes the int-dot GEMV at T = 1, the
            // batched rows at T <= 16 and the s8 GEMM at prefill -- the dense projections' own routes.
            const uint32_t F = cfg_.dense_ffn;
            if (w.shg_q8.qs) {
                q8_proj(mixed_, w.shg_q8, moe_gT_, H, F);
                q8_proj(mixed_, w.shu_q8, moe_uT_, H, F);
                swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * F);
                q8_proj(moe_hT_, w.shd_q8, blockout_, F, H);
            } else {
                proj(mixed_, w.ffn_gate_shexp, moe_gT_, H, F);
                proj(mixed_, w.ffn_up_shexp,   moe_uT_, H, F);
                swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * F);
                proj(moe_hT_, w.ffn_down_shexp, blockout_, F, H);
            }
        } else if (T == 1 && !dg1) {
            // ---- decode: per-token routed experts from the VRAM cache ------
            const sycl::half* x = mixed_;
            gemv_fp16(q, x, w.ffn_gate_inp, router_out_, H, cfg_.n_experts);
            q.memcpy(rout16.data(), router_out_, cfg_.n_experts * 2).wait();
            for (uint32_t e = 0; e < cfg_.n_experts; ++e) rout32[e] = float(rout16[e]);
            route_from_logits(rout32.data(), cfg_.n_experts, cfg_.n_experts_used, topk);
            hist_add(L, topk);
            // small_moe (expert-major small-T MoE) is OPT-IN: BOTH kernel
            // families were FALSIFIED as verify/decode defaults on spec2
            // A/B (2026-08-28 00:5x): dpas tiles round 95.5 -> 101.9 ms;
            // s-form tiles round 95.4 -> 100.5-101.3 (verifyA +4) — at
            // 1-4-row jobs the expert-major table has FEWER WGs (~27 jobs
            // vs ~40 picks) and the weight dedup saves nothing (L2 already
            // absorbs duplicate expert reads). The pick-major s-form
            // grouped kernels are locally optimal at these shapes; the
            // remaining down-kernel headroom is INSIDE gemv_q5_1_grouped
            // (19.1 ms/round at ~110 GB/s, Q5_1 unpack ALU-bound).
            // IE_Q4E_MOE_EXPMAJOR=1 re-enables (plus IE_Q4E_MOE_DPAS=1 for
            // the dpas family) — flips BOTH decode and verify (bvs binds).
            static const bool moe_expmajor =
                std::getenv("IE_Q4E_MOE_EXPMAJOR") != nullptr;
            if (moe_expmajor) {
                std::vector<std::vector<std::pair<uint32_t, float>>> tk1(1);
                tk1[0] = topk;
                small_moe(1, tk1, moe_acc_);
            } else {
            q.memset(moe_acc_, 0, H * sizeof(float));
            if (w.gate_bv.raw && !w.gate_bv.kq) quantize_q8_1s(q, x, act_q8s_, H);
            struct Pick { float wgt; uint8_t* slot; };
            std::vector<Pick> picks;
            picks.reserve(topk.size());
            for (const auto& [e, wgt] : topk) picks.push_back({wgt, ensure_slot(e)});
            for (const Pick& pk : picks) {
                const void* gp = pk.slot + ec.gate_off;
                const void* up = pk.slot + ec.up_off;
                const void* dp = pk.slot + ec.down_off;
                if (w.gate_bv.raw && !w.gate_bv.kq) {
                    gemv_q4_K_q8s(q, act_q8s_, gp, moe_g_, H, EF);
                    gemv_q4_K_q8s(q, act_q8s_, up, moe_u_, H, EF);
                } else if (w.gate_bv.kq) {
                    qwen4_bank_gemv(q, w.gate_bv.kind, x, gp, moe_g_, H, EF);
                    qwen4_bank_gemv(q, w.gate_bv.kind, x, up, moe_u_, H, EF);
                } else {
                    gemv_fp16(q, x, static_cast<const sycl::half*>(gp), moe_g_, H, EF);
                    gemv_fp16(q, x, static_cast<const sycl::half*>(up), moe_u_, H, EF);
                }
                swiglu(q, moe_g_, moe_u_, moe_h_, EF);
                if (w.down_bv.raw && !w.down_bv.kq)
                    gemv_q5_1(q, moe_h_, dp, moe_y_, EF, H);
                else if (w.down_bv.kq)
                    qwen4_bank_gemv(q, w.down_bv.kind, moe_h_, dp, moe_y_, EF, H);
                else
                    gemv_fp16(q, moe_h_, static_cast<const sycl::half*>(dp), moe_y_, EF, H);
                axpy_f16_to_f32(q, moe_acc_, moe_y_, pk.wgt, H);
            }
            }
            if (w.shg_q8.qs && dense_a16()) {
                gemv_q8_0_soa_f16_rows_dual(q, x, w.shg_q8.qs, w.shg_q8.d, sh_g_,
                                            w.shu_q8.qs, w.shu_q8.d, sh_u_,
                                            H, SEF, 1);
                swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
                gemv_q8_0_soa_f16_g(q, sh_h_, w.shd_q8.qs, w.shd_q8.d, sh_y_, SEF, H);
            } else if (w.shg_q8.qs) {
                quantize_q8_1(q, x, act_q8_, H);
                gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.shg_q8.qs, w.shg_q8.d, sh_g_, H, SEF);
                gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.shu_q8.qs, w.shu_q8.d, sh_u_, H, SEF);
                swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
                quantize_q8_1(q, sh_h_, act_q8_, SEF);
                gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.shd_q8.qs, w.shd_q8.d, sh_y_, SEF, H);
            } else {
                gemv_fp16(q, x, w.ffn_gate_shexp, sh_g_, H, SEF);
                gemv_fp16(q, x, w.ffn_up_shexp,   sh_u_, H, SEF);
                swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
                gemv_fp16(q, sh_h_, w.ffn_down_shexp, sh_y_, SEF, H);
            }
            gemv_fp16(q, x, w.ffn_gate_inp_shexp, sh_s_, H, 1);
            sigmoid_scalar_axpy(q, moe_acc_, sh_y_, sh_s_, H);
            cast_f32_to_f16(q, moe_acc_, blockout_, H);
        } else if (sv || dg1) {
            // ---- spec-verify MoE: expert-major weight reads, decode math ---
            // (also the T=1 grouped-decode body — see dg1 above)
            // Row-exact contract: (1) route from the f16-rounded per-row gemv
            // logits exactly as decode does (prefill's fp32-gemm routing flips
            // ~0.8% of near-tie picks — lossless-fatal); (2) expert kernels
            // are the per-row-exact batched variants; (3) fp32 accumulation
            // replays each row's top-k axpy sequence IN ORDER, shared expert
            // last — the same add order as the decode body.
            const uint32_t NU = cfg_.n_experts_used;
            gemv_fp16_rows(q, mixed_, H, w.ffn_gate_inp, router_all_,
                           cfg_.n_experts, H, cfg_.n_experts, T);
            sycl::half* r16 = h_router16_;   // pinned D2H target (no staging)
            // (Spin-polling this wait instead of blocking was A/B'd 2026-08-31:
            // 23.80 == 23.80 tok/s — wake-up latency is NOT the decode bubble.)
            // 2026-11-08 (IE_Q4E_HOIST_SHEXP): the router copy is ENQUEUED here; everything that does not depend on the
            // routing result -- the shared expert, its scalar gate, the MoE activation quantization -- is queued behind
            // it FIRST and the host waits after, so the GPU works through that while the host waits for the logits,
            // routes and resolves the slots. The in-order queue keeps the MoE kernels behind it; none of it reads an
            // expert slot, and everything before the copy has completed when the wait returns, so the copyq_ miss fills
            // below stay race-free as before. (=0: wait first, the old order.)
            // Device routing (IE_Q4E_DEV_ROUTE, the header's DevRoute note): the routing kernel writes the job table, the
            // weights and the counts the kernels below read, and the picks' experts for dr_settle; the host never waits.
            DevRoute* drt = (dr_fwd_ && L < droute_.size() && droute_[L].ok) ? &droute_[L] : nullptr;
            sycl::event route_ev;
            if (drt) {
                if (!drt->fill_ev.empty()) dr_map_layer(*drt, ec, q);   // the fills this forward's settle issued
                qwen4_route_jobs_dev(q, router_all_, T, cfg_.n_experts, NU, drt->slot_of, ecache_slots_, moe_tok_idx_,
                                     3u * 16 * NU, 3u * 16 * NU + 16, drt->ids);
                q.memcpy(drt->h_ids, drt->ids, uint64_t(T) * NU * sizeof(int32_t));
                drt->pend_T = T;
            } else {
                route_ev = q4e_copy_u16(q, r16, router_all_, uint64_t(T) * cfg_.n_experts);
            }
            const uint8_t* const* stab  = drt ? drt->tab : nullptr;       // gate / up rows
            const uint8_t* const* stabd = drt ? drt->tab + 2 : nullptr;   // the down entries
            std::chrono::steady_clock::time_point trw1;
            auto wait_route = [&] {
                const auto trw0 = std::chrono::steady_clock::now();
                if (!drt) route_ev.wait();
                trw1 = std::chrono::steady_clock::now();
                t_route_wait += std::chrono::duration<double>(trw1 - trw0).count();
            };
            const bool hoist = q4e_hoist_shexp();
            if (!hoist) wait_route();
            // Per-piece bank dispatch, mirroring the decode body: the real
            // UD file MIXES banks per layer (2 gate/up banks and 5 down banks
            // are F16-dequantized at load; raw == nullptr there). Coupling
            // them into one flag read raw Q4_K bytes as F16 on the mixed
            // layers -> the 2026-08-27 NaN regression.
            const bool gate_q8  = w.gate_bv.raw != nullptr && !w.gate_bv.kq;   // raw Q4_K (int-dot); kq = the A16 bank kernels
            const bool gate_kq  = w.gate_bv.kq;
            const bool down_q51 = w.down_bv.raw != nullptr && !w.down_bv.kq;
            const bool down_kq  = w.down_bv.kq;
            const bool gate_kq8 = gate_kq && q4e_kq_intdot() && qwen4_bank_has_q8dot(w.gate_bv.kind);   // the int-dot A8 variant
            const auto tms0 = std::chrono::steady_clock::now();
            // Shared expert FIRST: its kernels occupy the compute queue while
            // the host waits for the router copy and the routed experts' miss
            // fills then stream on copyq_ (no in-flight reader of a slot).
            // In-order q keeps the moe_gT_/uT_/hT_ scratch reuse safe.
            if (w.shg_q8.qs && dense_a16()) {
                // Row-exact A16 (same leaves as the decode body — the rows
                // kernel is per-row bit-identical to the T=1 leaf).
                gemv_q8_0_soa_f16_rows_dual(q, mixed_,
                                            w.shg_q8.qs, w.shg_q8.d, moe_gT_,
                                            w.shu_q8.qs, w.shu_q8.d, moe_uT_,
                                            H, SEF, T);
                swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * SEF);
                gemv_q8_0_soa_f16_rows(q, moe_hT_, w.shd_q8.qs, w.shd_q8.d,
                                       xg16_, SEF, H, T);
            } else if (w.shg_q8.qs) {
                // Row-exact int-dot (same leaves as the decode body — the
                // batched kernel is per-row bit-identical to the T=1 _g).
                quantize_q8_1(q, mixed_, act_q8T_, T * H);
                if (q4e_fused_shexp()) {
                    // gate + up in one launch, swiglu + the h quantization in one (see q4e_fused_shexp)
                    gemv_q8_0_soa_q8_batched_dual_sel(q, act_q8T_, w.shg_q8.qs, w.shg_q8.d, moe_gT_,
                                                      w.shu_q8.qs, w.shu_q8.d, moe_uT_, H, SEF, T);
                    swiglu_quant_q8_1(q, moe_gT_, moe_uT_, nullptr, act_q8T_, T * SEF);
                } else {
                    gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.shg_q8.qs, w.shg_q8.d,
                                                 moe_gT_, H, SEF, T);
                    gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.shu_q8.qs, w.shu_q8.d,
                                                 moe_uT_, H, SEF, T);
                    swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * SEF);
                    quantize_q8_1(q, moe_hT_, act_q8T_, T * SEF);
                }
                gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.shd_q8.qs, w.shd_q8.d,
                                             xg16_, SEF, H, T);
            } else {
                gemv_fp16_rows(q, mixed_, H, w.ffn_gate_shexp, moe_gT_, SEF, H, SEF, T);
                gemv_fp16_rows(q, mixed_, H, w.ffn_up_shexp,   moe_uT_, SEF, H, SEF, T);
                swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * SEF);
                gemv_fp16_rows(q, moe_hT_, SEF, w.ffn_down_shexp, xg16_, H, SEF, H, T);
            }
            gemv_fp16_dotrows(q, mixed_, H, w.ffn_gate_inp_shexp, sgateT_, H, T);
            if (gate_q8 || gate_kq8) quantize_q8_1s(q, mixed_, act_q8sT_, T * H);
            t_moe_submit += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tms0).count();
            if (hoist) wait_route();
            if (!drt) q4e_router_dump(r16, T, cfg_.n_experts);
            std::vector<std::vector<std::pair<uint32_t, float>>> tk(T);
            for (uint32_t vt = 0; vt < T && !drt; ++vt) {
                if (!droute_.empty()) {   // device routing on: the host routes with the device's numerics (dr_choose)
                    q4e_route_host_pairs(r16 + uint64_t(vt) * cfg_.n_experts, cfg_.n_experts, NU, tk[vt]);
                } else {
                    for (uint32_t e = 0; e < cfg_.n_experts; ++e)
                        rout32[e] = float(r16[uint64_t(vt) * cfg_.n_experts + e]);
                    route_from_logits(rout32.data(), cfg_.n_experts, NU, tk[vt]);
                }
                hist_add(L, tk[vt]);
            }
            t_route_host += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - trw1).count();
            const auto tms1 = std::chrono::steady_clock::now();
            bool red_done = false;   // the fused reduce wrote blockout_ (shared gate add + f16 cast included)
            {
                // Grouped path: ONE launch each for gate+up, swiglu, down,
                // and the ordered reduce — the verify launch storm was ~113
                // launches/layer and half the verify wall was host submit
                // time (2026-08-27 profile). (The shared expert and the
                // activation quantization are queued above the router wait.)
                // Slots resolved per expert in (vt, k) first-use order, then
                // the pick-major job list references them.
                // Same bulk-resolve invariant as the grouped prefill path:
                // the batch's distinct (owned) experts must fit the cache
                // simultaneously or later resolves evict earlier jobs'
                // slots. K=3 verify unions (<=41) fit every observed config;
                // fail fast rather than corrupt if a K/cache combo doesn't.
                if (!drt) {   // (device routing: a miss reads in place, any union fits)
                    std::vector<char> seen(cfg_.n_experts, 0);
                    uint32_t uni = 0;
                    for (uint32_t vt = 0; vt < T; ++vt)
                        for (const auto& pr : tk[vt]) {
                            const uint32_t e = pr.first;
                            if (e >= tp_e_lo_ && e < tp_e_hi_ && !seen[e]) {
                                seen[e] = 1; ++uni;
                            }
                        }
                    if (uni > ecache_usable_) {
                        block_err_ = "qwen4exp verify: expert union " +
                            std::to_string(uni) + " > ecache slots " +
                            std::to_string(ecache_usable_) +
                            " (layer " + std::to_string(L) +
                            ") — raise IE_Q4E_ECACHE_GB or lower K";
                        return;
                    }
                }
                static const bool moe_expmajor2 =
                    std::getenv("IE_Q4E_MOE_EXPMAJOR") != nullptr;
                if (moe_expmajor2 && !tp_sync_) {
                    // OPT-IN dpas expert-major verify MoE (falsified as the
                    // default — see the decode-side comment; kept as the A/B
                    // instrument for future small-M kernel work). Same
                    // small_moe as decode T=1 (one flag flips both). The
                    // spec3 expert-parallel path (tp_sync_) always keeps the
                    // pick-major s-form kernels below: its exchange protocol
                    // scatters peer cells into moe_yT_ at (vt,k)-cell rows,
                    // which the compact-row layout would break.
                    small_moe(T, tk, moe_accT_);
                } else {
                const uint64_t misses_before = ecache_misses;
                std::vector<int16_t> slot_of(cfg_.n_experts, -1);
                if (tp_sync_ && tp_cell_owner_.size() < uint64_t(T) * NU)
                    tp_cell_owner_.assign(uint64_t(T) * NU, 0);
                uint32_t P = drt ? T * NU : 0;   // (device routing: every pick a job, the table written on the device)
                // 2026-11-10 (IE_Q4E_HITS_FIRST, default on): the jobs whose expert was in the cache go to the front of
                // the table and their kernels are launched BEFORE the barrier that holds the compute queue behind the miss
                // fills; the jobs of the experts being filled run after it. The fills (copyq_) then stream while the
                // cached experts compute, instead of the card idling through them (~0.14 ms a miss; a 4-row verify
                // misses ~3 experts a layer). Every job is one (row, expert) pair writing its own cells, so the order of
                // the jobs and the number of launches change no bit. Not with device routing (no host-known misses) nor
                // the expert-parallel exchange.
                std::vector<int32_t> miss_jobs;      // (vt, slot, cell) of the jobs waiting on a fill
                std::vector<char> miss_e;
                const bool hits_first = q4e_hits_first() && !drt && !tp_sync_ && copyq_;
                std::vector<std::pair<uint32_t, uint32_t>> fills;   // the misses' copies, submitted after the hits' kernels
                if (hits_first) { miss_e.assign(cfg_.n_experts, 0); defer_fills = &fills; }
                // One H2D copy a layer (2026-11-08): the pick weights ride behind the pick table and the per-row counts,
                // at int offset W0 of the same pinned buffer; the reduce reads them from moe_tok_idx_ + W0.
                const uint32_t W0 = 3u * 16 * NU + 16;
                float* hw = reinterpret_cast<float*>(h_tok_idx_ + W0);
                for (uint32_t vt = 0; vt < T && !drt; ++vt) {
                    h_tok_idx_[3u * 16 * NU + vt] = int32_t(tk[vt].size());
                    for (uint32_t k = 0; k < uint32_t(tk[vt].size()); ++k) {
                        const uint32_t e = tk[vt][k].first;
                        hw[vt * NU + k] = tk[vt][k].second;
                        const bool own = e >= tp_e_lo_ && e < tp_e_hi_;
                        if (tp_sync_) tp_cell_owner_[vt * NU + k] = own ? 1 : 0;
                        // Verify expert-parallel: only owned experts get a
                        // job; peer cells arrive via tp_sync_ below.
                        if (!own) continue;
                        if (slot_of[e] < 0) {
                            const uint64_t m0 = ecache_misses;
                            slot_of[e] = int16_t(
                                (ensure_slot_on(copyq_ ? *copyq_ : q, e) -
                                 static_cast<uint8_t*>(ec.base)) /
                                ec.slot_bytes);
                            if (hits_first && ecache_misses != m0) miss_e[e] = 1;
                        }
                        if (hits_first && miss_e[e]) {
                            miss_jobs.insert(miss_jobs.end(), {int32_t(vt), int32_t(slot_of[e]), int32_t(vt * NU + k)});
                            continue;
                        }
                        h_tok_idx_[3u * P + 0] = int32_t(vt);
                        h_tok_idx_[3u * P + 1] = int32_t(slot_of[e]);
                        h_tok_idx_[3u * P + 2] = int32_t(vt * NU + k);
                        ++P;
                    }
                }
                const uint32_t P_hit = P;   // the jobs [0, P_hit) read no slot being filled
                for (size_t i = 0; i < miss_jobs.size(); i += 3, ++P) {
                    h_tok_idx_[3u * P + 0] = miss_jobs[i];
                    h_tok_idx_[3u * P + 1] = miss_jobs[i + 1];
                    h_tok_idx_[3u * P + 2] = miss_jobs[i + 2];
                }
                defer_fills = nullptr;
                const bool split = hits_first && P_hit != 0 && P_hit != P;
                // (not split: the fills go out here, before the barrier, as they did at each resolve)
                if (!split) { for (auto& f : fills) fill_slot(*copyq_, f.first, f.second); fills.clear(); }
                auto fills_barrier = [&] {
                    // Order every subsequent q submission behind the copyq_
                    // fills (cross-queue; q drained at the router wait, so
                    // this is the only ordering the fills need).
                    if (misses_before != ecache_misses && copyq_)
                        q.ext_oneapi_submit_barrier(
                            {copyq_->ext_oneapi_submit_barrier()});
                };
                if (!split) fills_barrier();
                if (!drt) q4e_copy_u32(q, moe_tok_idx_, h_tok_idx_, W0 + uint64_t(T) * NU);
                static const bool no_g1  = std::getenv("IE_Q4E_SV_NO_G1") != nullptr;
                static const bool no_g2  = std::getenv("IE_Q4E_SV_NO_G2") != nullptr;
                static const bool no_red = std::getenv("IE_Q4E_SV_NO_RED") != nullptr;
                // the routed experts' kernels over the jobs [j0, j0 + jn) of the table
                auto run_jobs = [&](uint32_t j0, uint32_t jn) {
                    const int32_t* jt = moe_tok_idx_ + 3u * j0;
                    sycl::half* jh = moe_hT_ + uint64_t(j0) * EF;
                    sycl::half* jg = moe_gT_ + uint64_t(j0) * EF;
                    sycl::half* ju = moe_uT_ + uint64_t(j0) * EF;
                    bool sw_done = false;   // the fused-epilogue kernels write jh themselves (IE_Q4E_FUSED_SWIGLU)
                    if (gate_kq8 && q4e_fused_swiglu()) {
                        qwen4_bank_gemv_grouped_dual_q8s_swiglu(q, w.gate_bv.kind, act_q8sT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, jt, jh, H, EF, jn, {}, stab);
                        sw_done = true;
                    } else if (gate_kq8) {
                        qwen4_bank_gemv_grouped_dual_q8s(q, w.gate_bv.kind, act_q8sT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, jt, jg, ju, H, EF, jn, {}, stab);
                    } else if (gate_kq && q4e_fused_swiglu()) {
                        qwen4_bank_gemv_grouped_dual_swiglu(q, w.gate_bv.kind, mixed_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, jt, jh, H, EF, jn, {}, stab);
                        sw_done = true;
                    } else if (gate_kq) {
                        qwen4_bank_gemv_grouped_dual(q, w.gate_bv.kind, mixed_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, jt, jg, ju, H, EF, jn, {}, stab);
                    } else if (!gate_q8) {
                        // F16 gate/up banks (pre-dequantized at load): per-pick
                        // decode leaves on the slot's F16 slices.
                        for (uint32_t pk = 0; pk < jn; ++pk) {
                            const uint32_t vt = uint32_t(h_tok_idx_[3u * (j0 + pk) + 0]);
                            const uint8_t* slot = static_cast<uint8_t*>(ec.base) +
                                uint64_t(h_tok_idx_[3u * (j0 + pk) + 1]) * ec.slot_bytes;
                            const sycl::half* x = mixed_ + uint64_t(vt) * H;
                            gemv_fp16(q, x,
                                      reinterpret_cast<const sycl::half*>(slot + ec.gate_off),
                                      jg + uint64_t(pk) * EF, H, EF);
                            gemv_fp16(q, x,
                                      reinterpret_cast<const sycl::half*>(slot + ec.up_off),
                                      ju + uint64_t(pk) * EF, H, EF);
                        }
                    } else if (no_g1) {
                        // Bisect alt: per-pick solo gate/up (decode kernels).
                        for (uint32_t pk = 0; pk < jn; ++pk) {
                            const uint32_t vt = uint32_t(h_tok_idx_[3u * (j0 + pk) + 0]);
                            const uint8_t* slot = static_cast<uint8_t*>(ec.base) +
                                uint64_t(h_tok_idx_[3u * (j0 + pk) + 1]) * ec.slot_bytes;
                            const uint8_t* xq = static_cast<const uint8_t*>(act_q8sT_) +
                                uint64_t(vt) * (H / 32) * sizeof(block_q8_1s);
                            gemv_q4_K_q8s(q, xq, slot + ec.gate_off,
                                          jg + uint64_t(pk) * EF, H, EF);
                            gemv_q4_K_q8s(q, xq, slot + ec.up_off,
                                          ju + uint64_t(pk) * EF, H, EF);
                        }
                    } else if (q4e_fused_swiglu()) {
                        gemv_q4_K_q8s_grouped_dual_swiglu(q, act_q8sT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, jt,
                            jh, H, EF, jn, {}, stab);
                        sw_done = true;
                    } else {
                        gemv_q4_K_q8s_grouped_dual(q, act_q8sT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, jt,
                            jg, ju, H, EF, jn, {}, stab);
                    }
                    if (!sw_done) swiglu(q, jg, ju, jh, uint64_t(jn) * EF);
                    if (down_kq) {
                        qwen4_bank_gemv_grouped(q, w.down_bv.kind, jh,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, jt, moe_yT_, H, EF, H, jn, {}, stabd);
                    } else if (!down_q51) {
                        for (uint32_t pk = 0; pk < jn; ++pk) {
                            const uint8_t* slot = static_cast<uint8_t*>(ec.base) +
                                uint64_t(h_tok_idx_[3u * (j0 + pk) + 1]) * ec.slot_bytes;
                            gemv_fp16(q, jh + uint64_t(pk) * EF,
                                      reinterpret_cast<const sycl::half*>(slot + ec.down_off),
                                      moe_yT_ + uint64_t(h_tok_idx_[3u * (j0 + pk) + 2]) * H,
                                      EF, H);
                        }
                    } else if (no_g2) {
                        for (uint32_t pk = 0; pk < jn; ++pk) {
                            const uint8_t* slot = static_cast<uint8_t*>(ec.base) +
                                uint64_t(h_tok_idx_[3u * (j0 + pk) + 1]) * ec.slot_bytes;
                            gemv_q5_1(q, jh + uint64_t(pk) * EF,
                                      slot + ec.down_off,
                                      moe_yT_ + uint64_t(h_tok_idx_[3u * (j0 + pk) + 2]) * H,
                                      EF, H);
                        }
                    } else {
                        gemv_q5_1_grouped(q, jh,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, jt, moe_yT_, H, EF, H, jn, {}, stabd);
                    }
                };
                if (split) {
                    // The table's upload and the cached experts' kernels are queued BEFORE the fills: the table is a
                    // copy too, and behind the fills on the copy engine it held the kernels back (the first version of
                    // this order measured no gain for that reason; tests/unit/fill_overlap_bench shows the overlap).
                    // (fills before or after the hits' launches: measured the same, 40.22 / 40.20 tok/s)
                    run_jobs(0, P_hit);        // the cached experts compute while the fills stream
                    for (auto& f : fills) fill_slot(*copyq_, f.first, f.second);
                    fills_barrier();
                    run_jobs(P_hit, P - P_hit);
                } else run_jobs(0, P);
                if (tp_sync_) tp_sync_(L);
                // Ordered reduce: each row's top-k axpy sequence in k order —
                // the decode body's exact fp32 add chain, one launch.
                if (no_red) {
                    q.memset(moe_accT_, 0, uint64_t(T) * H * sizeof(float));
                    for (uint32_t vt = 0; vt < T; ++vt)
                        for (uint32_t k = 0; k < uint32_t(tk[vt].size()); ++k)
                            axpy_f16_to_f32(q, moe_accT_ + uint64_t(vt) * H,
                                            moe_yT_ + (uint64_t(vt) * NU + k) * H,
                                            tk[vt][k].second, H);
                } else if (q4e_fused_reduce()) {
                    // The ordered reduce with the shared expert's gated add and the f16 cast in the same launch
                    // (2026-11-08): a = sum_k w_k y_k in k order, a += sigmoid(s[vt]) * sh_y[i], blockout = f16(a) --
                    // sigmoid_scalar_axpy's and cast_f32_to_f16's expressions on the same fp32 values, bit-identical to
                    // the three launches. moe_accT_ still receives the fp32 sum.
                    const float* wtab = reinterpret_cast<const float*>(moe_tok_idx_ + W0);
                    const int32_t* cnt = moe_tok_idx_ + 3u * 16 * NU;
                    const sycl::half* ys = moe_yT_;
                    const sycl::half* shy = xg16_;
                    const sycl::half* sg = sgateT_;
                    float* acc = moe_accT_;
                    sycl::half* out16 = blockout_;
                    const uint32_t NU_ = NU, H_ = H;
                    q.parallel_for(sycl::range<1>(uint64_t(T) * H), [=](sycl::id<1> i) {
                        const uint32_t vt = uint32_t(i / H_);
                        const uint32_t hh = uint32_t(i % H_);
                        float a = 0.f;
                        const int32_t nk = cnt[vt];
                        for (int32_t k = 0; k < nk; ++k)
                            a += wtab[vt * NU_ + uint32_t(k)] *
                                 float(ys[(uint64_t(vt) * NU_ + uint32_t(k)) * H_ + hh]);
                        const float sv = float(sg[vt]);
                        a += (1.f / (1.f + sycl::exp(-sv))) * float(shy[i]);
                        acc[i] = a;
                        out16[i] = sycl::half(a);
                    });
                    red_done = true;
                } else {
                    const float* wtab = reinterpret_cast<const float*>(moe_tok_idx_ + W0);
                    const int32_t* cnt = moe_tok_idx_ + 3u * 16 * NU;
                    const sycl::half* ys = moe_yT_;
                    float* acc = moe_accT_;
                    const uint32_t NU_ = NU, H_ = H;
                    q.parallel_for(sycl::range<1>(uint64_t(T) * H), [=](sycl::id<1> i) {
                        const uint32_t vt = uint32_t(i / H_);
                        const uint32_t hh = uint32_t(i % H_);
                        float a = 0.f;
                        const int32_t nk = cnt[vt];
                        for (int32_t k = 0; k < nk; ++k)
                            a += wtab[vt * NU_ + uint32_t(k)] *
                                 float(ys[(uint64_t(vt) * NU_ + uint32_t(k)) * H_ + hh]);
                        acc[i] = a;
                    });
                }
                }
            }
            t_moe_submit += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tms1).count();
            if (!red_done) {
                for (uint32_t vt = 0; vt < T; ++vt)
                    sigmoid_scalar_axpy(q, moe_accT_ + uint64_t(vt) * H,
                                        xg16_ + uint64_t(vt) * H, sgateT_ + vt, H);
                cast_f32_to_f16(q, moe_accT_, blockout_, uint64_t(T) * H);
            }
        } else {
            // ---- prefill: EXPERT-MAJOR batching — each hit expert's slices
            // are read once per chunk and applied to all its tokens with the
            // batched kernels (gemv_q4_K_q8_batched / gemm_q5_1 / gemm_fp16).
            // Router logits stay FP32 end-to-end here: gemm_fp16's C is fp32
            // already, and routing from f16-rounded logits flips ~0.8% of
            // top-10 picks at near-ties (T=2600 parity: 20/2600 rows off by
            // one expert). D2H the fp32 C directly.
            gemm_fp16(q, mixed_, w.ffn_gate_inp, gemm_c_, T, cfg_.n_experts, H);
            std::vector<float> rall(uint64_t(T) * cfg_.n_experts);
            q.memcpy(rall.data(), gemm_c_, rall.size() * sizeof(float)).wait();
            // Route all T tokens; the softmax+top-k loop is host CPU time
            // (~5 us/token x T x 48 layers), so it runs parallel-for over
            // tokens into per-token slots, then buckets by expert serially
            // (bucketing must stay ordered for determinism).
            std::vector<std::vector<std::pair<int32_t, float>>> by_e(cfg_.n_experts);
            std::vector<std::vector<std::pair<uint32_t, float>>> tk(T);
            {
                const uint32_t nw =
                    (T >= 64 && !std::getenv("IE_Q4E_ROUTE_SERIAL")) ? 8u : 1u;
                std::vector<std::future<void>> fs;
                for (uint32_t w2 = 0; w2 < nw; ++w2) {
                    const uint32_t t0 = T * w2 / nw, t1 = T * (w2 + 1) / nw;
                    fs.push_back(std::async(std::launch::async, [&, t0, t1]() {
                        for (uint32_t t = t0; t < t1; ++t) {
                            route_from_logits(rall.data() + uint64_t(t) * cfg_.n_experts,
                                              cfg_.n_experts,
                                              cfg_.n_experts_used, tk[t]);
                            hist_add(L, tk[t]);
                        }
                    }));
                }
                for (auto& f : fs) f.get();
            }
            for (uint32_t t = 0; t < T; ++t)
                for (const auto& [e, wgt] : tk[t]) by_e[e].push_back({int32_t(t), wgt});
            const bool q8p = w.gate_bv.raw != nullptr && !w.gate_bv.kq;   // raw Q4_K; kq = the A16 bank kernels
            const bool gate_kq = w.gate_bv.kq;
            q.memset(moe_accT_, 0, uint64_t(T) * H * sizeof(float));
            // One host->device shot for all token index/weight lists.
            struct EJob { uint32_t e, off, n; uint8_t* slot; uint8_t grp = 2; };   // grp: 0 resident, 1 pinned, 2 miss
            std::vector<EJob> jobs2;
            uint32_t off = 0;
            for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
                if (by_e[e].empty()) continue;
                jobs2.push_back({e, off, uint32_t(by_e[e].size()), nullptr});
                off += uint32_t(by_e[e].size());
            }
            // 2026-10-22: scan-resistant prefill residency, IE_Q4E_PF_RING = R slots (default 96; 0 = the LRU as before). A
            // 2048-token chunk routes ~every expert of a layer, and the LRU over e-ascending waves then evicts each
            // resident expert just before its turn (a cyclic scan larger than the cache: ~0 % hits, every chunk uploads
            // the whole bank). With a ring: the experts resident at the pass's start keep their slots for the pass (at
            // most usable - R of them, the most recently used; last_use pinned, ensure_slot_on keeps the pin on a hit),
            // every miss streams through the other R slots, and a wave holds <= R / 2 unpinned jobs, so its refills
            // still land only on slots read by waves <= i - 2 (the cq fence below). Job order: the unpinned residents
            // first (hits, consumed before the ring evicts them), the pinned block (hits, no uploads, any wave size),
            // then the misses. The per-token reduce keeps its e-ascending cell order, so the output is the e-ascending
            // pass's bit for bit. Only the grouped path (which restores the stamps) runs it. Measured 2026-10-22
            // (UD-Q4_K_XL, two cards, ctx 40000, unique 2K / 8K / 16K / 32K prompts, ie-prompt-bench): R = 0 461 / 677 /
            // 712 / 725 tok/s, R = 64 562 / 897 / 952 / 956, R = 96 628 / 978 / 1031 / 1006, R = 128 575 / 914 / 977 /
            // 985; greedy text and the 4096-token PPL identical to R = 0.
            // Unset = 96 slots, at most 5/8 of the usable ones (96 was the best of 64 / 96 / 128 at 257 slots AND at 157,
            // where 3/8 of the slots = 58 measured 1 % slower; a tiny cache keeps 3/8 pinned); IE_Q4E_PF_RING=N = N, 0 = off.
            static const uint32_t pf_ring_env = [] {
                const char* v = std::getenv("IE_Q4E_PF_RING"); return v ? uint32_t(std::max(0, std::atoi(v))) : UINT32_MAX; }();
            const uint32_t pf_ring_want = pf_ring_env == UINT32_MAX ? std::max(16u, std::min(96u, ecache_usable_ * 5u / 8u)) : pf_ring_env;
            const bool pf_f16ok = (H % 128 == 0) && (EF % 128 == 0);
            const bool pf_grouped = std::getenv("IE_Q4E_NO_PREFILL_GROUPED") == nullptr &&
                                    (q8p || gate_kq || pf_f16ok) && (w.down_bv.raw != nullptr || pf_f16ok);
            const uint32_t pf_ring = (pf_ring_want && pf_grouped && T >= 64 && ecache_usable_ > 32)
                ? std::min(std::max(pf_ring_want, 16u), ecache_usable_) : 0u;
            // Short continuations can put cached experts and the first misses in one wave,
            // delaying all its cached work behind the fills. Separate that boundary without changing residency,
            // kernels, or the e-ascending reduction. Nominal 1K tool turns measured 1184-1187 rows with framing;
            // keep full daily cold-pipeline pieces (2048 rows) and larger chunks on the measured wave layout.
            static const bool pf_hits_first_env = [] {
                const char* v = std::getenv("IE_Q4E_PF_HITS_FIRST"); return v && v[0] == '1'; }();
            const bool pf_hits_first = pf_hits_first_env && pf_ring && T < 2048 && start_pos > 0;
            // OPT-IN inter-turn reuse experiment. Within-pass uploads are already minimal: choose what survives,
            // using the current chunk's route counts. Do not combine policies with static expert pins or SLRU.
            // Independent of PF_HITS_FIRST (leave that off for a matched retention A/B).
            static const bool pf_retain_freq_env = [] {
                const char* v = std::getenv("IE_Q4E_PF_RETAIN_FREQ"); return v && v[0] == '1'; }();
            const bool pf_retain_freq = pf_retain_freq_env && pf_ring && T < 2048 && start_pos > 0 &&
                                        expert_pin_.empty() && !ecache_slru_;
            const uint64_t pf_miss0 = ecache_misses;
            if (prefill_stats_on_ && pf_grouped) {
                ++prefill_stat_.layers;
                prefill_stat_.jobs += jobs2.size();
                for (const auto& jb : jobs2) prefill_stat_.resident += ec.slot_of[jb.e] >= 0;
            }
            std::vector<uint32_t> pf_pinned;
            if (pf_ring) {
                if (pf_pin_mask_.size() < ecache_slots_) pf_pin_mask_.assign(ecache_slots_, 0);
                const uint32_t keep_max = ecache_usable_ - pf_ring;
                std::vector<std::pair<uint64_t, size_t>> res;   // (last_use, job) of the routed experts already resident
                for (size_t ji = 0; ji < jobs2.size(); ++ji) {
                    const int32_t sl = ec.slot_of[jobs2[ji].e];
                    if (sl >= 0) { res.push_back({ec.last_use[uint32_t(sl)], ji}); jobs2[ji].grp = 0; }
                }
                if (pf_retain_freq)
                    std::sort(res.begin(), res.end(), [&](const auto& a, const auto& b) {
                        return q4e_prefill_pin_before(jobs2[a.second], a.first, jobs2[b.second], b.first);
                    });
                else
                    std::sort(res.begin(), res.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                if (res.size() > keep_max) res.resize(keep_max);
                for (const auto& [stamp, ji] : res) {
                    const uint32_t sl = uint32_t(ec.slot_of[jobs2[ji].e]);
                    jobs2[ji].grp = 1;
                    pf_pinned.push_back(sl);
                    pf_pin_mask_[sl] = 1;
                    ec.last_use[sl] = UINT64_MAX - 1;   // (UINT64_MAX = a quarantined slot)
                }
                if (pf_retain_freq)
                    std::sort(jobs2.begin(), jobs2.end(), [](const EJob& a, const EJob& b) {
                        return q4e_prefill_retention_before(a, b);
                    });
                else
                    std::stable_sort(jobs2.begin(), jobs2.end(), [](const EJob& a, const EJob& b) { return a.grp < b.grp; });
            }
            off = 0;
            for (auto& jb : jobs2) {
                for (uint32_t k2 = 0; k2 < jb.n; ++k2) {
                    h_tok_idx_[off + k2] = by_e[jb.e][k2].first;
                    h_tok_w_[off + k2]   = by_e[jb.e][k2].second;
                }
                jb.off = off;
                off += jb.n;
            }
            q.memcpy(moe_tok_idx_, h_tok_idx_, off * sizeof(int32_t));
            q.memcpy(moe_tok_w_,   h_tok_w_,   off * sizeof(float));
            // NOTE: slot resolution must interleave with kernel launches so
            // eviction never invalidates a slot a pending launch reads: the
            // per-expert path resolves+launches job by job; the grouped path
            // resolves+launches WAVES of <= ecache_slots_ jobs (below).
            const uint32_t q8row = (H / 32) * uint32_t(sizeof(block_q8_1x));
            static const bool grouped_pre =
                std::getenv("IE_Q4E_NO_PREFILL_GROUPED") == nullptr;
            // PER-PIECE grouped dispatch (2026-08-27): gate/up and down pick
            // their kernels independently — raw banks take the int-dot/dpas
            // tiles, F16-dequantized banks (the UD file's 2 Q5_K gate/up +
            // 5 Q8_0 down banks) take gemm_f16_grouped_tiles over the same
            // job table. Before this, ANY f16 piece sent the whole layer to
            // the per-expert path (~7K submits + 210 ms busy per 1024-chunk).
            const bool gate_raw = q8p;
            const bool down_raw = w.down_bv.raw != nullptr && !w.down_bv.kq;   // raw Q5_1
            const bool down_kq  = w.down_bv.kq;
            const bool f16tiles_ok = (H % 128 == 0) && (EF % 128 == 0);
            if (grouped_pre && (gate_raw || gate_kq || f16tiles_ok) &&
                (down_raw || down_kq || f16tiles_ok)) {
                // GROUPED prefill MoE (2026-08-27): ONE launch per stage per
                // WAVE over a tile-job table — the per-expert chunk launches
                // under-occupied the device (10-40 WGs each on the in-order
                // queue; the XMX A/B lost 35% to the same effect). Kernel
                // math is the chunked path's verbatim; the ordered per-token
                // reduce replays the e-ascending scatter order -> outputs
                // bit-identical to the per-expert path.
                //
                // WAVE-FLUSH (2026-08-27): resolving the WHOLE job table
                // before one launch is wrong once the chunk's expert union
                // exceeds the slot count — later resolves evict slots earlier
                // jobs point into (chunked-PPL corruption 16.79 vs 6.29 at
                // 512-chunks on 113 slots). Segmenting the e-ascending table
                // into waves of <= ecache_slots_ jobs is eviction-safe: each
                // in-wave resolve marks its slot MRU, so an in-wave miss can
                // only evict a slot OUTSIDE the wave, and wave i+1's refills
                // queue (in-order) after wave i's kernels. H2D traffic equals
                // the per-expert path's (same experts, same LRU, same order).
                {
                    std::vector<uint32_t> nk(T, 0);
                    // a token's cells stay e-ascending (the reduce order) whatever order the jobs run in: the cell is
                    // the job's row offset plus the pair's index (== the old running counter when jobs2 is e-ascending)
                    std::vector<uint32_t> off_of_e(cfg_.n_experts, 0);
                    for (const auto& jb : jobs2) off_of_e[jb.e] = jb.off;
                    for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
                        uint32_t j2 = 0;
                        for (const auto& pr : by_e[e]) {
                            const uint32_t t2 = uint32_t(pr.first);
                            h_cells_[uint64_t(t2) * cfg_.n_experts_used + nk[t2]] =
                                int32_t(off_of_e[e] + j2);
                            ++nk[t2]; ++j2;
                        }
                    }
                    for (uint32_t t2 = 0; t2 < T; ++t2)
                        h_cells_[uint64_t(T) * cfg_.n_experts_used + t2] =
                            int32_t(nk[t2]);
                }
                q.memcpy(moe_cells_, h_cells_.data(),
                         (uint64_t(T) * cfg_.n_experts_used + T) * sizeof(int32_t));
                static const bool xmx_grp =
                    std::getenv("IE_Q4E_PREFILL_XMX") != nullptr;
                static const bool no_dpas =
                    std::getenv("IE_Q4E_NO_DPAS") != nullptr;
                static const bool no_dpas5 =
                    std::getenv("IE_Q4E_NO_DPAS") != nullptr ||
                    std::getenv("IE_Q4E_NO_DPAS_DOWN") != nullptr;
                const bool use_xmx = gate_raw && xmx_grp &&
                                     EF % 64 == 0 && H % 256 == 0;
                const bool gate_kqd = gate_kq && q4e_kq_dpas(w.gate_bv.kind);                                  // int8-DPAS tiles
                const bool gate_kq8 = gate_kqd || (gate_kq && q4e_kq_intdot() && qwen4_bank_has_q8dot(w.gate_bv.kind));   // Q8_1s rows
                if (!gate_kq8 && (use_xmx || !gate_raw)) {
                    // F16 activation rows: the env'd q4k-xmx path and the
                    // f16-bank gate/up piece both consume xg16_.
                    gather_bytes_rows(q, reinterpret_cast<const uint8_t*>(mixed_),
                                      reinterpret_cast<uint8_t*>(xg16_),
                                      moe_tok_idx_, off, H * 2);
                } else {
                    quantize_q8_1s(q, mixed_, act_q8sT_, T * H);
                    const uint32_t q8srow = (H / 32) * uint32_t(sizeof(block_q8_1s));
                    gather_bytes_rows(q, static_cast<const uint8_t*>(act_q8sT_),
                                      static_cast<uint8_t*>(xg_q8s_), moe_tok_idx_,
                                      off, q8srow);
                }
                // COPY-QUEUE PREFETCH (2026-08-27): expert refills land on
                // copyq_ so wave i+1's H2D overlaps wave i's kernels (probe:
                // uploads run ~161 us/miss ~ PCIe-serial on the critical
                // path — 25% of a 4096-chunk's wall even after big-chunk).
                // Safety: waves shrink to HALF the cache, so wave i+1's LRU
                // evictions can only take slots last touched in waves <= i-1
                // ... concretely: waves i and i-1 together fill the cache and
                // hold the MRU stamps, so wave i+1 evicts only slots from
                // waves <= i-2 (or earlier chunks) — its refills gate on wave
                // i-1's kernel-done event. Waves 0/1 gate on a q-fence
                // covering every prior q reader (previous chunks, decode,
                // verify). Each wave's kernels barrier on the wave's own
                // refills, so q stays ordered after cq and later q-side slot
                // users can never race a pending copy. IE_Q4E_NO_COPYQ=1
                // restores same-queue uploads and full-cache waves.
                static const bool no_copyq =
                    std::getenv("IE_Q4E_NO_COPYQ") != nullptr;
                const bool prefetch = !no_copyq && copyq_ != nullptr;
                const uint32_t wave_max = pf_ring ? std::max(1u, pf_ring / 2)
                    : prefetch ? std::max(1u, ecache_usable_ / 2) : ecache_usable_;
                sycl::queue& cq = prefetch ? *copyq_ : q;
                sycl::event qfence, kdone[2];
                if (prefetch) qfence = q.ext_oneapi_submit_barrier();
                uint32_t J = 0, wi = 0;
                for (size_t wj0 = 0; wj0 < jobs2.size(); ) {
                    const size_t wj1 = q4e_prefill_wave_end(jobs2, wj0, wave_max, pf_hits_first);
                    // Shortening a wave still bounds each of the two in-flight waves to <= half the unpinned
                    // slots. The existing kdone[wi & 1] fence covers all earlier readers; pinned slots never evict.
                    const uint64_t wave_h0 = ecache_hits, wave_m0 = ecache_misses;
                    const uint32_t J0 = J;
                    const uint32_t row0 = jobs2[wj0].off;
                    const uint32_t row1 = jobs2[wj1 - 1].off + jobs2[wj1 - 1].n;
                    if (prefetch)
                        cq.ext_oneapi_submit_barrier(
                            {wi < 2 ? qfence : kdone[wi & 1]});
                    for (size_t ji = wj0; ji < wj1; ++ji) {
                        EJob& jb = jobs2[ji];
                        jb.slot = ensure_slot_on(cq, jb.e);
                        const int32_t si = int32_t(
                            (jb.slot - static_cast<uint8_t*>(ec.base)) / ec.slot_bytes);
                        for (uint32_t j0 = 0; j0 < jb.n; j0 += 16) {
                            h_tiles_[4u * J + 0] = int32_t(jb.off + j0);
                            h_tiles_[4u * J + 1] = int32_t(std::min(16u, jb.n - j0));
                            h_tiles_[4u * J + 2] = si;
                            h_tiles_[4u * J + 3] = int32_t(jb.off + j0);
                            ++J;
                        }
                    }
                    if (prefill_stats_on_) {
                        ++prefill_stat_.waves;
                        const uint64_t hits = ecache_hits - wave_h0, misses = ecache_misses - wave_m0;
                        if (hits && misses) {
                            ++prefill_stat_.mixed_waves;
                            prefill_stat_.resident_at_fence += hits;
                        }
                    }
                    // Disjoint host/device tile slices per wave: wave i+1's
                    // build never touches the slice wave i's async copy reads.
                    q.memcpy(moe_tiles_ + 4u * J0, h_tiles_.data() + 4u * J0,
                             4u * (J - J0) * sizeof(int32_t));
                    // Fence this wave's kernels behind its own cq refills.
                    if (prefetch)
                        q.ext_oneapi_submit_barrier(
                            {cq.ext_oneapi_submit_barrier()});
                    const int32_t* wt = moe_tiles_ + 4u * J0;
                    const uint32_t Jw = J - J0;
                    if (gate_kqd) {
                        // raw Q5_K / Q6_K (Q8_0 opt-in) gate/up banks through the int8-DPAS tiles (IE_Q4E_NO_DPAS = the s-form)
                        qwen4_bank_gemv_grouped_tiles_q8d(q, w.gate_bv.kind, xg_q8s_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt, moe_gT_, moe_uT_, H, EF, Jw);
                    } else if (gate_kq8) {
                        // raw Q5_K / Q6_K gate/up banks through the int-dot A8 tiles (the s-form)
                        qwen4_bank_gemv_grouped_tiles_q8s(q, w.gate_bv.kind, xg_q8s_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt, moe_gT_, moe_uT_, H, EF, Jw);
                    } else if (gate_kq) {
                        // raw Q8_0 / Q5_K / Q6_K gate/up banks: the A16 bank tiles off the slot slices (dual pass)
                        qwen4_bank_gemv_grouped_tiles(q, w.gate_bv.kind, xg16_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt, moe_gT_, moe_uT_, H, EF, Jw, 2);
                    } else if (!gate_raw) {
                        // F16 gate/up banks: grouped XMX gemm straight off
                        // the slot slices (dual pass).
                        gemm_f16_grouped_tiles(q, xg16_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt,
                            moe_gT_, moe_uT_, H, EF, Jw, 2);
                    } else if (use_xmx) {
                        gemm_q4_K_xmx_grouped(q, xg16_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt,
                            moe_gT_, moe_uT_, H, EF, Jw);
                    } else if (no_dpas) {
                        gemv_q4_K_q8s_grouped_tiles(q, xg_q8s_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt,
                            moe_gT_, moe_uT_, H, EF, Jw);
                    } else {
                        // int8-DPAS grouped MoE (2026-08-27, ie-q4k-bench):
                        // gate/up 2.3x, down 3.2x over the s-form/pick tiles
                        // (66 -> 151 and 37 -> 121 eff GB/s). dpas-form fp
                        // order; prefill numerics gated by chunked PPL +
                        // run2 bit-eq. IE_Q4E_NO_DPAS=1 restores the s-form.
                        gemv_q4_K_q8d_grouped_tiles(q, xg_q8s_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.gate_off, ec.up_off, wt,
                            moe_gT_, moe_uT_, H, EF, Jw);
                    }
                    swiglu(q, moe_gT_ + uint64_t(row0) * EF,
                           moe_uT_ + uint64_t(row0) * EF,
                           moe_hT_ + uint64_t(row0) * EF,
                           uint64_t(row1 - row0) * EF);
                    sycl::event kev;   // wave's last slot-reader (kdone gate)
                    if (down_kq && q4e_kq_dpas_down(w.down_bv.kind)) {
                        // raw Q8_0 down bank through the exact-int f16-DPAS down tiles (IE_Q4E_KQ_DPAS_DOWN=1)
                        kev = qwen4_bank_gemv_grouped_tiles_down_f16d(q, w.down_bv.kind, moe_hT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, wt, moe_yT_, EF, H, Jw);
                    } else if (down_kq) {
                        // raw Q8_0 / Q5_0 / Q4_0 down bank: the A16 bank tiles
                        kev = qwen4_bank_gemv_grouped_tiles(q, w.down_bv.kind, moe_hT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, 0, wt, moe_yT_, nullptr, EF, H, Jw, 1);
                    } else if (!down_raw) {
                        // F16 down bank: single-mat grouped XMX gemm.
                        kev = gemm_f16_grouped_tiles(q, moe_hT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, 0, wt, moe_yT_, nullptr, EF, H, Jw, 1);
                    } else if (no_dpas5) {
                        kev = gemv_q5_1_grouped_tiles(q, moe_hT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, wt, moe_yT_, EF, H, Jw);
                    } else {
                        q51_block_rowsums(q, moe_hT_ + uint64_t(row0) * EF,
                                          row1 - row0, EF,
                                          moe_rsum_ + uint64_t(row0) * (EF / 32));
                        kev = gemv_q5_1_f16d_grouped_tiles(q, moe_hT_,
                            static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                            ec.down_off, wt, moe_yT_, moe_rsum_, EF, H, Jw);
                    }
                    kdone[wi & 1] = kev;
                    ++wi;
                    wj0 = wj1;
                }
                if (pf_retain_freq) {
                    for (uint32_t sl : pf_pinned) pf_pin_mask_[sl] = 0;
                    // No restamping during the wave loop: its monotonic generations are the refill-fence proof.
                    // All reads are now queued; the next forward's existing fences protect them. Rank actual survivors,
                    // not stale jb.slot values, and let hot ring entries compete with hot pinned residents on decode.
                    q4e_prefill_restamp(jobs2, ec.slot_of, ec.expert_in, ec.last_use, ecache_clock_);
                } else {
                    for (uint32_t sl : pf_pinned) { pf_pin_mask_[sl] = 0; ec.last_use[sl] = ++ecache_clock_; }   // used this pass
                }
                if (prefill_stats_on_) {
                    const uint64_t uploads = ecache_misses - pf_miss0;
                    prefill_stat_.uploads += uploads;
                    prefill_stat_.bytes += uploads * ec.slot_bytes;
                }
                {
                    const int32_t* cells = moe_cells_;
                    const int32_t* nk = moe_cells_ + uint64_t(T) * cfg_.n_experts_used;
                    const float* wtab = moe_tok_w_;
                    const sycl::half* ys = moe_yT_;
                    float* acc = moe_accT_;
                    const uint32_t NU_ = cfg_.n_experts_used, H_ = H;
                    q.parallel_for(sycl::range<1>(uint64_t(T) * H), [=](sycl::id<1> i) {
                        const uint32_t t2 = uint32_t(i / H_);
                        const uint32_t hh = uint32_t(i % H_);
                        float a = 0.f;
                        const int32_t n2 = nk[t2];
                        for (int32_t k = 0; k < n2; ++k) {
                            const uint32_t c = uint32_t(cells[uint64_t(t2) * NU_ + uint32_t(k)]);
                            a += wtab[c] * float(ys[uint64_t(c) * H_ + hh]);
                        }
                        acc[i] = a;
                    });
                }
            } else {
            if (q8p) quantize_q8_1(q, mixed_, act_q8T_, T * H);
            for (EJob& jb : jobs2) {
                jb.slot = ensure_slot(jb.e);
                const int32_t* idx = moe_tok_idx_ + jb.off;
                const float*   wv  = moe_tok_w_ + jb.off;
                const void* gp = jb.slot + ec.gate_off;
                const void* up = jb.slot + ec.up_off;
                const void* dp = jb.slot + ec.down_off;
                static const bool xmx_pre =
                    std::getenv("IE_Q4E_PREFILL_XMX") != nullptr;
                if (q8p && xmx_pre && EF % 64 == 0 && H % 256 == 0) {
                    // A/B (2026-08-27): dpas joint_matrix GEMM on the raw
                    // Q4_K slices, F16 activations — the qwen36 prefill
                    // pattern (M_TILE 16, weight dequant amortized in SLM).
                    // Different numerics than the int-dot default (f16 A vs
                    // q8): prefill-only, PPL/parity-gated before default-on.
                    gather_bytes_rows(q, reinterpret_cast<const uint8_t*>(mixed_),
                                      reinterpret_cast<uint8_t*>(xg16_), idx, jb.n, H * 2);
                    for (uint32_t j0 = 0; j0 < jb.n; j0 += 16) {
                        const uint32_t jn = std::min(16u, jb.n - j0);
                        const sycl::half* xa = xg16_ + uint64_t(j0) * H;
                        gemm_q4_K_xmx(q, xa, gp, moe_gT_ + uint64_t(j0) * EF,
                                      jn, H, EF);
                        gemm_q4_K_xmx(q, xa, up, moe_uT_ + uint64_t(j0) * EF,
                                      jn, H, EF);
                    }
                } else if (q8p) {
                    gather_bytes_rows(q, static_cast<const uint8_t*>(act_q8T_),
                                      static_cast<uint8_t*>(xg_q8_), idx, jb.n, q8row);
                    // gemv_q4_K_q8_batched has a HARD T_MAX=16 (acc[16]
                    // registers — gemv_q8dot.cpp:384; beyond it the kernel
                    // silently corrupts: caught by the T=2600 QSA parity gate
                    // 2026-08-27). Chunk the gathered rows at 16.
                    for (uint32_t j0 = 0; j0 < jb.n; j0 += 16) {
                        const uint32_t jn = std::min(16u, jb.n - j0);
                        const uint8_t* xo = static_cast<const uint8_t*>(xg_q8_) +
                                            uint64_t(j0) * q8row;
                        gemv_q4_K_q8_batched(q, xo, gp,
                                             moe_gT_ + uint64_t(j0) * EF, H, EF, jn);
                        gemv_q4_K_q8_batched(q, xo, up,
                                             moe_uT_ + uint64_t(j0) * EF, H, EF, jn);
                    }
                } else if (w.gate_bv.kq) {
                    gather_bytes_rows(q, reinterpret_cast<const uint8_t*>(mixed_),
                                      reinterpret_cast<uint8_t*>(xg16_), idx, jb.n, H * 2);
                    qwen4_bank_gemm(q, w.gate_bv.kind, xg16_, gp, moe_gT_, jb.n, H, EF);
                    qwen4_bank_gemm(q, w.gate_bv.kind, xg16_, up, moe_uT_, jb.n, H, EF);
                } else {
                    gather_bytes_rows(q, reinterpret_cast<const uint8_t*>(mixed_),
                                      reinterpret_cast<uint8_t*>(xg16_), idx, jb.n, H * 2);
                    gemm_fp16(q, xg16_, static_cast<const sycl::half*>(gp), gemm_c_, jb.n, EF, H);
                    cast_fp32_to_fp16(q, gemm_c_, moe_gT_, uint64_t(jb.n) * EF);
                    gemm_fp16(q, xg16_, static_cast<const sycl::half*>(up), gemm_c_, jb.n, EF, H);
                    cast_fp32_to_fp16(q, gemm_c_, moe_uT_, uint64_t(jb.n) * EF);
                }
                swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(jb.n) * EF);
                if (w.down_bv.kq) {
                    qwen4_bank_gemm(q, w.down_bv.kind, moe_hT_, dp, moe_yT_, jb.n, EF, H);
                } else if (w.down_bv.raw) {
                    if (std::getenv("IE_Q4E_DBG_Q51CHUNK")) {
                        for (uint32_t j0 = 0; j0 < jb.n; j0 += 16)
                            gemm_q5_1(q, moe_hT_ + uint64_t(j0) * EF, dp,
                                      moe_yT_ + uint64_t(j0) * H,
                                      std::min(16u, jb.n - j0), EF, H);
                    } else {
                        gemm_q5_1(q, moe_hT_, dp, moe_yT_, jb.n, EF, H);
                    }
                } else {
                    gemm_fp16(q, moe_hT_, static_cast<const sycl::half*>(dp), gemm_c_, jb.n, H, EF);
                    cast_fp32_to_fp16(q, gemm_c_, moe_yT_, uint64_t(jb.n) * H);
                }
                scatter_axpy_rows(q, moe_accT_, moe_yT_, idx, wv, jb.n, H);
            }
            }
            // Shared expert, batched (SEF == EF on the real file; the moe_*T_
            // buffers are sized EF so this holds — guarded).
            if (SEF <= EF) {
                if (w.shg_q8.qs) {
                    q8_proj(mixed_, w.shg_q8, moe_gT_, H, SEF);
                    q8_proj(mixed_, w.shu_q8, moe_uT_, H, SEF);
                    swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * SEF);
                    q8_proj(moe_hT_, w.shd_q8, moe_yT_, SEF, H);
                } else {
                    proj(mixed_, w.ffn_gate_shexp, moe_gT_, H, SEF);
                    proj(mixed_, w.ffn_up_shexp,   moe_uT_, H, SEF);
                    swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(T) * SEF);
                    proj(moe_hT_, w.ffn_down_shexp, moe_yT_, SEF, H);
                }
                // N=1 stays on gemv_fp16: the decode-certified path (gemm at
                // N=1 is an untested tile edge; parity flagged the batched form).
                gemv_fp16_dotrows(q, mixed_, H, w.ffn_gate_inp_shexp,
                                  sgateT_, H, T);
                sigmoid_rows_axpy(q, moe_accT_, moe_yT_, sgateT_, T, H);
            } else {
                for (uint32_t t = 0; t < T; ++t) {
                    const sycl::half* x = mixed_ + uint64_t(t) * H;
                    if (w.shg_q8.qs && dense_a16()) {
                        gemv_q8_0_soa_f16_g(q, x, w.shg_q8.qs, w.shg_q8.d, sh_g_, H, SEF);
                        gemv_q8_0_soa_f16_g(q, x, w.shu_q8.qs, w.shu_q8.d, sh_u_, H, SEF);
                        swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
                        gemv_q8_0_soa_f16_g(q, sh_h_, w.shd_q8.qs, w.shd_q8.d, sh_y_, SEF, H);
                    } else if (w.shg_q8.qs) {
                        quantize_q8_1(q, x, act_q8_, H);
                        gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.shg_q8.qs, w.shg_q8.d, sh_g_, H, SEF);
                        gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.shu_q8.qs, w.shu_q8.d, sh_u_, H, SEF);
                        swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
                        quantize_q8_1(q, sh_h_, act_q8_, SEF);
                        gemv_q8_0_soa_q8_g_sel(q, act_q8_, w.shd_q8.qs, w.shd_q8.d, sh_y_, SEF, H);
                    } else {
                        gemv_fp16(q, x, w.ffn_gate_shexp, sh_g_, H, SEF);
                        gemv_fp16(q, x, w.ffn_up_shexp,   sh_u_, H, SEF);
                        swiglu(q, sh_g_, sh_u_, sh_h_, SEF);
                        gemv_fp16(q, sh_h_, w.ffn_down_shexp, sh_y_, SEF, H);
                    }
                    gemv_fp16(q, x, w.ffn_gate_inp_shexp, sh_s_, H, 1);
                    sigmoid_scalar_axpy(q, moe_accT_ + uint64_t(t) * H, sh_y_, sh_s_, H);
                }
            }
            cast_f32_to_f16(q, moe_accT_, blockout_, uint64_t(T) * H);
        }
        if (cap) grab(cap->moe_out, blockout_);
        pf(Q4ePfProf::kMoe);
        {   // Diagnostic: IE_Q4E_DUMP_BLK=<file> appends blockout_ [T,H] f16 per stage
            static const char* dump_blk = std::getenv("IE_Q4E_DUMP_BLK");
            if (dump_blk) {
                q.wait();
                std::vector<sycl::half> hb(uint64_t(T) * H);
                q.memcpy(hb.data(), blockout_, hb.size() * 2).wait();
                if (FILE* f = std::fopen(dump_blk, "ab")) {
                    std::fwrite(hb.data(), 2, hb.size(), f); std::fclose(f);
                }
            }
        }
        {   // the NEXT block's attention-site norm rides on this combine when that block runs here next: same card, not a
            // PLE block (PLE rewrites the wide state first), no capture in flight; the handoff is hc_xn_layer_ / hc_xn_T_
            const bool next_xn = q4e_hc_cnorm() && T <= 16 && !cap && L + 1 < layer_hi_ && !cfg_.is_ple_layer(L + 1);
            if (next_xn) {
                qwen4_hc_combine_norm(q, wide_, blockout_, inj_, layers_[L + 1].hc_attn_norm, xn_ws_, T, H, cfg_.hc_count, eps);
                hc_xn_layer_ = L + 1; hc_xn_T_ = T;
            } else {
                qwen4_hc_combine(q, wide_, blockout_, inj_, T, H, cfg_.hc_count);
                hc_xn_layer_ = UINT32_MAX;
            }
        }
        pf(Q4ePfProf::kHc);
}

// ============== device routing (option 2 phase 3): the header's DevRoute note ==============

std::string Qwen4ExpModel::dr_init() {
    if (!q4e_dev_route() || ecache_slru_ || ecache_.empty() || ecache_slots_ == 0) return {};   // (SLRU: host routing only)
    sycl::queue& q = alloc_->queue();
    const sycl::context ctx = q.get_context();
    const uint32_t E = cfg_.n_experts, NU = cfg_.n_experts_used, S = ecache_slots_;
    if (droute_.size() != cfg_.n_layers) droute_.assign(cfg_.n_layers, DevRoute{});
    uint32_t n_ok = 0, n_moe = 0;
    try {
        for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
            ECache& ec = ecache_[L];
            DevRoute& d = droute_[L];
            d.ok = false;
            if (!ec.base) continue;
            ++n_moe;
            const Qwen4ExpLayer& w = layers_[L];
            // every bank streamed raw from pinned host USM of this queue's context: the kernels read a miss there
            const auto pinned = [&](const Qwen4ExpLayer::BankView& bv) {
                return bv.raw != nullptr && sycl::get_pointer_type(bv.raw, ctx) == sycl::usm::alloc::host;
            };
            if (!pinned(w.gate_bv) || !pinned(w.up_bv) || !pinned(w.down_bv)) continue;
            if (!d.tab || d.tab_rows < S + E) {
                void* p = alloc_->malloc(uint64_t(S + E) * 3 * sizeof(void*));
                if (!p) return "qwen4exp device routing: the slot table alloc failed";
                owned_.push_back(p);
                d.tab = static_cast<const uint8_t**>(p);
                d.tab_rows = S + E;
            }
            if (!d.slot_of) {
                void* p = alloc_->malloc(uint64_t(E) * sizeof(int16_t));
                if (!p) return "qwen4exp device routing: the map alloc failed";
                owned_.push_back(p);
                d.slot_of = static_cast<int16_t*>(p);
            }
            if (!d.ids) {
                void* p = alloc_->malloc(uint64_t(16) * NU * sizeof(int32_t));
                if (!p) return "qwen4exp device routing: the ids alloc failed";
                owned_.push_back(p);
                d.ids = static_cast<int32_t*>(p);
            }
            if (!d.h_ids) {
                void* p = sycl::malloc_host(uint64_t(16) * NU * sizeof(int32_t), q);
                if (!p) return "qwen4exp device routing: the pinned ids alloc failed";
                owned_.push_back(p);
                d.h_ids = static_cast<int32_t*>(p);
            }
            if (!d.h_map) {
                void* p = sycl::malloc_host(uint64_t(E) * sizeof(int16_t), q);
                if (!p) return "qwen4exp device routing: the pinned map alloc failed";
                owned_.push_back(p);
                d.h_map = static_cast<int16_t*>(p);
            }
            std::vector<const uint8_t*> t(uint64_t(S + E) * 3);
            const uint8_t* base = static_cast<const uint8_t*>(ec.base);
            for (uint32_t s = 0; s < S; ++s) {
                t[uint64_t(s) * 3 + 0] = base + uint64_t(s) * ec.slot_bytes + ec.gate_off;
                t[uint64_t(s) * 3 + 1] = base + uint64_t(s) * ec.slot_bytes + ec.up_off;
                t[uint64_t(s) * 3 + 2] = base + uint64_t(s) * ec.slot_bytes + ec.down_off;
            }
            for (uint32_t e = 0; e < E; ++e) {
                t[uint64_t(S + e) * 3 + 0] = w.gate_bv.raw + uint64_t(e) * w.gate_bv.slice_bytes;
                t[uint64_t(S + e) * 3 + 1] = w.up_bv.raw   + uint64_t(e) * w.up_bv.slice_bytes;
                t[uint64_t(S + e) * 3 + 2] = w.down_bv.raw + uint64_t(e) * w.down_bv.slice_bytes;
            }
            q.memcpy(d.tab, t.data(), t.size() * sizeof(void*)).wait();
            std::copy(ec.slot_of.begin(), ec.slot_of.end(), d.h_map);
            q.memcpy(d.slot_of, d.h_map, uint64_t(E) * sizeof(int16_t)).wait();
            d.pend_T = 0;
            d.fill_e.clear(); d.fill_s.clear(); d.fill_ev.clear();
            d.filling.assign(S, 0);
            d.dirty = false;
            d.ok = true;
            ++n_ok;
        }
    } catch (const sycl::exception& x) {
        return std::string("qwen4exp device routing init: ") + x.what();
    }
    std::fprintf(stderr, "[qwen4exp] device routing (IE_Q4E_DEV_ROUTE=0 = off): %u of %u MoE layers can route on the device "
                         "(decode / verify; a miss reads its expert from the pinned bank in place, the cache refills one "
                         "forward late)\n", n_ok, n_moe);
    return {};
}

// One pick's LRU stamp, as ensure_slot_on stamps it (the prefill ring's pin, the pin set).
void Qwen4ExpModel::dr_stamp(ECache& ec, uint32_t L, uint32_t sl, uint32_t e) {
    ec.last_use[sl] = ++ecache_clock_;
    if (sl < pf_pin_mask_.size() && pf_pin_mask_[sl]) ec.last_use[sl] = UINT64_MAX - 1;
    if (!expert_pin_.empty() && expert_pin_[uint64_t(L) * cfg_.n_experts + e]) ec.last_use[sl] = UINT64_MAX - 2;
}

void Qwen4ExpModel::dr_settle() {
    if (droute_.empty()) return;
    sycl::queue& q = alloc_->queue();
    sycl::queue& fq = copyq_ ? *copyq_ : q;
    const uint32_t E = cfg_.n_experts, NU = cfg_.n_experts_used;
    bool pend = false;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) pend = pend || (droute_[L].ok && droute_[L].pend_T);
    if (pend) q.wait();   // the picks' D2H (a forward that returned on an error did not drain the queue)
    bool dirty = false;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) dirty = dirty || (droute_[L].ok && droute_[L].dirty);
    if (dirty && copyq_)   // a host-routed forward's fills (its own barriers ordered its kernels, not this upload)
        q.ext_oneapi_submit_barrier({copyq_->ext_oneapi_submit_barrier()});
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        DevRoute& d = droute_[L];
        if (!d.ok) continue;
        ECache& ec = ecache_[L];
        const Qwen4ExpLayer& w = layers_[L];
        if (d.dirty) {   // the host path moved experts: the device map follows (async; h_map untouched until the next settle)
            std::copy(ec.slot_of.begin(), ec.slot_of.end(), d.h_map);
            q.memcpy(d.slot_of, d.h_map, uint64_t(E) * sizeof(int16_t));
            d.dirty = false;
        }
        // a fill mapped during the last forward (dr_map_layer: q waited on its event) is done: only the unmapped stay filling
        std::fill(d.filling.begin(), d.filling.end(), uint8_t(0));
        for (const uint32_t fs : d.fill_s) d.filling[fs] = 1;
        // 1. fills that are done: the expert's map entry, on q behind the fill's event
        if (!d.fill_ev.empty()) {
            size_t keep = 0;
            for (size_t i = 0; i < d.fill_ev.size(); ++i) {
                const bool done = d.fill_ev[i].get_info<sycl::info::event::command_execution_status>() ==
                                  sycl::info::event_command_status::complete;
                if (done) {
                    const uint32_t e = d.fill_e[i], s = d.fill_s[i];
                    d.filling[s] = 0;
                    if (ec.expert_in[s] == int32_t(e)) {
                        d.h_map[e] = int16_t(s);
                        q.memcpy(d.slot_of + e, d.h_map + e, sizeof(int16_t), d.fill_ev[i]);
                    }
                } else {
                    d.fill_e[keep] = d.fill_e[i]; d.fill_s[keep] = d.fill_s[i]; d.fill_ev[keep] = d.fill_ev[i];
                    ++keep;
                }
            }
            d.fill_e.resize(keep); d.fill_s.resize(keep); d.fill_ev.resize(keep);
        }
        // 2. the last device-routed forward's picks: hits stamped, misses get a victim and a fill
        if (d.pend_T) {
            const uint32_t n = d.pend_T * NU;
            std::vector<std::pair<uint32_t, float>> hp;
            if (!expert_hist_.empty()) hp.reserve(n);
            for (uint32_t p = 0; p < n; ++p) {
                const uint32_t e = uint32_t(d.h_ids[p]);
                if (e >= E) continue;
                if (!expert_hist_.empty()) hp.emplace_back(e, 0.f);
                int32_t sl = ec.slot_of[e];
                if (sl >= 0 && !d.filling[uint32_t(sl)]) { ++ecache_hits; dr_stamp(ec, L, uint32_t(sl), e); continue; }
                ++dr_reads_host_;
                if (sl >= 0) { ++ecache_hits; dr_stamp(ec, L, uint32_t(sl), e); continue; }   // its fill is in flight
                ++ecache_misses;
                uint32_t v = UINT32_MAX; uint64_t best = UINT64_MAX;
                for (uint32_t c2 = 0; c2 < ecache_slots_; ++c2)
                    if (!d.filling[c2] && ec.last_use[c2] < best) { best = ec.last_use[c2]; v = c2; }
                if (v == UINT32_MAX) continue;   // every slot filling or quarantined: stay a host read
                if (const int32_t old = ec.expert_in[v]; old >= 0) {
                    ec.slot_of[old] = -1;
                    d.h_map[old] = -1;
                    q.memcpy(d.slot_of + old, d.h_map + old, sizeof(int16_t));   // before any later routing (in order)
                }
                ec.expert_in[v] = int32_t(e);
                ec.slot_of[e] = int16_t(v);
                dr_stamp(ec, L, v, e);
                uint8_t* dst = static_cast<uint8_t*>(ec.base) + uint64_t(v) * ec.slot_bytes;
                fq.memcpy(dst + ec.gate_off, w.gate_bv.raw + uint64_t(e) * w.gate_bv.slice_bytes, w.gate_bv.slice_bytes);
                fq.memcpy(dst + ec.up_off,   w.up_bv.raw   + uint64_t(e) * w.up_bv.slice_bytes,   w.up_bv.slice_bytes);
                sycl::event ev = fq.memcpy(dst + ec.down_off, w.down_bv.raw + uint64_t(e) * w.down_bv.slice_bytes,
                                           w.down_bv.slice_bytes);
                d.filling[v] = 1;
                d.fill_e.push_back(e); d.fill_s.push_back(v); d.fill_ev.push_back(ev);
            }
            if (!hp.empty()) hist_add(L, hp);
            d.pend_T = 0;
        }
    }
}

void Qwen4ExpModel::dr_host_path() {
    if (droute_.empty()) return;
    dr_settle();
    sycl::queue& q = alloc_->queue();
    bool any = false;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) any = any || (droute_[L].ok && !droute_[L].fill_ev.empty());
    if (any && copyq_) q.ext_oneapi_submit_barrier({copyq_->ext_oneapi_submit_barrier()});
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        DevRoute& d = droute_[L];
        if (!d.ok) continue;
        d.fill_e.clear(); d.fill_s.clear(); d.fill_ev.clear();
        std::fill(d.filling.begin(), d.filling.end(), uint8_t(0));
        d.dirty = true;   // the host path's ensure_slot_on moves experts; the next settle uploads the map
    }
}

// The layer's fills from this forward's settle get their map entries now, on q behind each fill's event, just before the
// layer's routing: the expert is a VRAM hit in this forward already (no second read from the host bank). The fills run
// in layer order on copyq_ while the earlier layers compute, so q rarely waits here.
void Qwen4ExpModel::dr_map_layer(DevRoute& d, const ECache& ec, sycl::queue& q) {
    for (size_t i = 0; i < d.fill_ev.size(); ++i) {
        const uint32_t e = d.fill_e[i], s = d.fill_s[i];
        if (ec.expert_in[s] != int32_t(e)) continue;
        d.h_map[e] = int16_t(s);
        q.memcpy(d.slot_of + e, d.h_map + e, sizeof(int16_t), d.fill_ev[i]);
    }
    d.fill_e.clear(); d.fill_s.clear(); d.fill_ev.clear();   // (filling[] clears at the next settle)
}

bool Qwen4ExpModel::dr_choose(bool eligible) {
    dr_settle();   // the last forward's picks counted first (a device-routed forward counts at the settle)
    const uint64_t h = ecache_hits - dr_h0_, m = ecache_misses - dr_m0_;
    if (dr_last_dv_ && h + m) dr_miss_ema_ = 0.7 * dr_miss_ema_ + 0.3 * double(m) / double(h + m);
    dr_h0_ = ecache_hits;
    dr_m0_ = ecache_misses;
    dr_last_dv_ = eligible;
    static const double mx = [] { const char* v = std::getenv("IE_Q4E_DEV_ROUTE_MISS"); return v ? std::atof(v) : 0.02; }();
    const bool dev = eligible && dr_miss_ema_ <= mx;
    if (eligible) ++(dev ? dr_fwd_dev_ : dr_fwd_host_);
    return dev;
}

std::string Qwen4ExpModel::run_block_parity(uint32_t L, const float* wide_in_host,
                                             uint32_t T, const int32_t* tokens_host,
                                             float* wide_out_host, ParityCapture* cap) {
    if (T == 0 || T > max_chunk_) return "qwen4exp parity: bad T";
    if (L >= cfg_.n_layers) return "qwen4exp parity: bad layer";
    if (cfg_.is_ple_layer(L) && !tokens_host)
        return "qwen4exp parity: PLE block needs token ids";
    sycl::queue& q = alloc_->queue();
    const uint64_t n = uint64_t(T) * cfg_.hc_count * cfg_.hidden;
    q.memcpy(wide_, wide_in_host, n * sizeof(float));
    {   // positions 0..T-1 (fresh-cache oracle convention)
        std::vector<int32_t> pos(T);
        for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(t);
        q.memcpy(d_pos_, pos.data(), T * sizeof(int32_t)).wait();
    }
    if (!droute_.empty()) { dr_fwd_ = false; dr_host_path(); }
    hc_xn_layer_ = UINT32_MAX;
    run_block(L, T, /*start_pos=*/0, tokens_host, cap);
    if (!block_err_.empty()) {
        std::string e; e.swap(block_err_);
        return e;
    }
    q.wait();
    q.memcpy(wide_out_host, wide_, n * sizeof(float)).wait();
    return {};
}

std::string Qwen4ExpModel::forward(const int32_t* tokens_host, uint32_t T,
                                   uint32_t start_pos, sycl::half* logits_out) {
    if (T == 0 || T > max_chunk_) return "qwen4exp forward: bad T";
    if (start_pos + T > max_ctx_)
        return "qwen4exp forward: ctx " + std::to_string(start_pos + T) +
               " > max_ctx " + std::to_string(max_ctx_);
    return forward_range(tokens_host, T, start_pos, nullptr, nullptr, logits_out);
}

std::string Qwen4ExpModel::forward_range(const int32_t* tokens_host, uint32_t T,
                                         uint32_t start_pos,
                                         const float* wide_in_host,
                                         float* wide_out_host,
                                         sycl::half* logits_out,
                                         bool wide_in_device) {
    if (T == 0 || T > max_chunk_) return "qwen4exp forward: bad T";
    // Refuse past max_ctx HERE, not only in forward(): run2 drove this entry
    // straight past a 2051-slot KV into unmapped VAs — the 2026-08-27 03:08
    // xe pagefault flood ("Fault response: Unsuccessful -ENOENT").
    if (start_pos + T > max_ctx_)
        return "qwen4exp forward_range: ctx " + std::to_string(start_pos + T) +
               " > max_ctx " + std::to_string(max_ctx_);
    struct FwdNote {   // IE_Q4E_FWD_STATS
        Qwen4ExpModel* m; uint32_t kind, rows; uint64_t h0, m0; std::chrono::steady_clock::time_point t0; double f0; uint64_t e0;
        uint32_t pos; PrefillStat p0;
        ~FwdNote() {
            if (!m) return;
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (m->fwd_stats_on_) m->fwd_stat_add(kind, rows, wall_ms,
                            m->ecache_hits + m->ecache_misses - h0 - m0, m->ecache_misses - m0, (m->t_fill_host - f0) * 1e3,
                            m->ecache_evictions - e0);
            const auto& p = m->prefill_stat_;
            if (m->prefill_stats_on_ && p.layers != p0.layers)
                std::fprintf(stderr, "[qwen4exp PREFILL] layers %u-%u pos %u rows %u wall %.2f ms; grouped layers %llu "
                    "jobs %llu resident %llu uploads %llu expert_H2D_MiB %.2f fill_submit_ms %.2f "
                    "waves %llu mixed_waves %llu resident_jobs_at_upload_fence %llu\n",
                    m->layer_lo_, m->layer_hi_, pos, rows, wall_ms,
                    (unsigned long long)(p.layers - p0.layers), (unsigned long long)(p.jobs - p0.jobs),
                    (unsigned long long)(p.resident - p0.resident), (unsigned long long)(p.uploads - p0.uploads),
                    double(p.bytes - p0.bytes) / 1048576.0, (m->t_fill_host - f0) * 1e3,
                    (unsigned long long)(p.waves - p0.waves), (unsigned long long)(p.mixed_waves - p0.mixed_waves),
                    (unsigned long long)(p.resident_at_fence - p0.resident_at_fence));
        }
    } fwd_note{(fwd_stats_on_ || prefill_stats_on_) ? this : nullptr, spec_verify_ ? 1u : 0u, T, ecache_hits, ecache_misses,
               std::chrono::steady_clock::now(), t_fill_host, ecache_evictions, start_pos, prefill_stat_};
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden;
    const float eps = cfg_.rms_eps;
    if (tokens_host) {
        q.memcpy(d_tokens_, tokens_host, T * sizeof(int32_t));
    }
    {
        std::vector<int32_t> pos(T);
        for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(start_pos + t);
        q.memcpy(d_pos_, pos.data(), T * sizeof(int32_t)).wait();
    }
    if (mrope_n_) {
        // Vision M-RoPE streams for this chunk ([3, T] stream-major). Prompt
        // positions come from the staged table; decode continuation ropes at
        // (linear + delta) on all streams (14_mrope.md §4.2). d_pos_ above
        // stays linear — the QSA mask/topk consumers require token indices.
        std::vector<int32_t> p3(size_t(3) * T);
        for (uint32_t s = 0; s < 3; ++s)
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t ap = start_pos + t;
                p3[size_t(s) * T + t] = ap < mrope_n_
                    ? mrope3_[size_t(s) * mrope_n_ + ap]
                    : int32_t(ap) + mrope_delta_;
            }
        q.memcpy(d_pos3_, p3.data(), p3.size() * sizeof(int32_t)).wait();
    }
    if (wide_in_device) {
        // wide_ already holds this range's input — the previous stage
        // PUSHED it over P2P (see set_wide_peer). Nothing to stage.
    } else if (wide_in_host) {
        q.memcpy(wide_, wide_in_host,
                 uint64_t(T) * cfg_.hc_count * H * sizeof(float)).wait();
    } else {
        if (layer_lo_ != 0 || !has_embed()) return "qwen4exp: head stage needs layer 0";
        embed_rows(tokens_host, T);
        for (const VisSpan& vs : vis_spans_) {
            // Vision splice: staged ViT rows overwrite the gathered embed rows
            // where this chunk overlaps [t0, t0+n). In-order queue ⇒ ordered
            // after the gather, before the stream expand.
            const uint32_t lo = std::max(start_pos, vs.t0);
            const uint32_t hi = std::min(start_pos + T, vs.t0 + vs.n);
            if (lo < hi)
                q.memcpy(emb_ + uint64_t(lo - start_pos) * H,
                         vis_rows_.data() +
                             (uint64_t(vs.row0) + (lo - vs.t0)) * H,
                         uint64_t(hi - lo) * H * sizeof(sycl::half));
        }
        qwen4_hc_expand_streams(q, emb_, wide_, T, H, cfg_.hc_count);
    }

    if (spec_verify_ && T >= 1 && T <= 16) {
        // A verify forward that EXTENDS the previous one (start == pos + T)
        // appends its per-position checkpoints after the existing slabs —
        // T=1 (overlapped with the draft) + T=K chunk-splits are bit-exact
        // (every sv op is per-row or streaming), and commit_verify() then
        // sees one uniform [vck_T_] slab range.
        const bool extends = vck_T_ > 0 && start_pos == vck_pos_ + vck_T_ &&
                             vck_T_ + T <= 16;
        const uint32_t need = extends ? vck_T_ + T : T;
        if (need > 8) return "qwen4exp: verify T beyond checkpoint cap 8";
        // One fixed 8-slab allocation (covers K<=7): a grow-realloc would strand the append case's earlier rows
        // (2026-10-23: vck_alloc; init_runtime makes them up front when set_verify_rows asked, before the cache is sized)
        if (vck_cap_ < 8)
            if (auto e = vck_alloc(ple_conv_state_ != nullptr); !e.empty()) return e;
        if (extends) {
            vck_base_ = vck_T_;
            vck_T_ += T;
        } else {
            vck_base_ = 0;
            vck_T_ = T;
            vck_pos_ = start_pos;
        }
    }

    if (!droute_.empty()) {
        // device routing (the header's DevRoute note): decode on the grouped body and verify; anything else routes on the
        // host and first settles the device-routed state (q4e_dr_host_only: the switches whose paths need the host's picks)
        dr_fwd_ = dr_choose(!q4e_dr_host_only() && !tp_sync_ && (T == 1 || (spec_verify_ && T <= 16)));
        if (!dr_fwd_) dr_host_path();
    }
    hc_xn_layer_ = UINT32_MAX;   // no pre-normed state carries into this forward's first block
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        run_block(L, T, start_pos, tokens_host, nullptr);
        if (!block_err_.empty()) {
            std::string e; e.swap(block_err_);
            return e;
        }
        // Diagnostic: IE_Q4E_DUMP_WIDE=<file> appends the post-block wide
        // state [T, hc, H] f32 per layer (cross-process first-divergence hunt).
        static const char* dump_wide = std::getenv("IE_Q4E_DUMP_WIDE");
        if (dump_wide) {
            q.wait();
            std::vector<float> hw(uint64_t(T) * cfg_.hc_count * H);
            q.memcpy(hw.data(), wide_, hw.size() * sizeof(float)).wait();
            if (FILE* f = std::fopen(dump_wide, "ab")) {
                std::fwrite(hw.data(), sizeof(float), hw.size(), f);
                std::fclose(f);
            }
        }
    }

    if (wide_out_host) {
        q.wait();
        if (wide_peer_) {
            // P2P PUSH from this device's queue into the peer stage's
            // wide_ — replaces the D2H+H2D host bounce. The host-side
            // wait keeps the cross-queue ordering the bounce provided.
            q.memcpy(wide_peer_, wide_,
                     uint64_t(T) * cfg_.hc_count * H * sizeof(float)).wait();
            return {};
        }
        q.memcpy(wide_out_host, wide_,
                 uint64_t(T) * cfg_.hc_count * H * sizeof(float)).wait();
        return {};
    }
    if (layer_hi_ != cfg_.n_layers || (!lm_head && !lmh_q8.qs))
        return "qwen4exp: tail stage needs the last layer";
    // Final HC merge (the model's output "norm") + lm_head on the last token.
    if (T > 16 && hc_prefill_gemm() && out_hc_down_t)
        qwen4_hc_mix_prefill(q, wide_, out_hc_norm, out_hc_down_t, out_hc_up_t,
                 nullptr, xn_ws_, hc_x16_, hc_lo16_, gemm_c_, mixed_, nullptr,
                 T, H, cfg_.hc_count, cfg_.hc_low_rank, eps);
    else if (spec_verify_ && T > 4 && T <= 16) {
        // the verify rows' merge in <= 4-row chunks (the v3 grid, as the T == 1 step; known_bugs 48 -- see hc_mix_sv)
        const uint32_t Dw = cfg_.hc_count * H, R = cfg_.hc_low_rank;
        for (uint32_t r0 = 0; r0 < T; r0 += 4)
            qwen4_hc_mix_v2(q, wide_ + uint64_t(r0) * Dw, out_hc_norm, out_hc_down, out_hc_up, nullptr,
                            xn_ws_ + uint64_t(r0) * Dw, lo_ws_ + uint64_t(r0) * R, mixed_ + uint64_t(r0) * H, nullptr,
                            std::min(4u, T - r0), H, cfg_.hc_count, R, eps, {}, hc8_for(out_hc_down));
    } else
        qwen4_hc_mix_v2(q, wide_, out_hc_norm, out_hc_down, out_hc_up, nullptr,
                 xn_ws_, lo_ws_, mixed_, nullptr, T, H, cfg_.hc_count,
                 cfg_.hc_low_rank, eps, {}, hc8_for(out_hc_down));
    static const bool use_q8_lmh = qwen4exp_dense_q8();
    if (use_q8_lmh && lmh_q8.qs && dense_a16()) {
        gemv_q8_0_soa_f16_g(q, mixed_ + uint64_t(T - 1) * H, lmh_q8.qs,
                            lmh_q8.d, logits_out ? logits_out : logits_,
                            H, cfg_.vocab);
    } else if (use_q8_lmh && lmh_q8.qs) {
        quantize_q8_1(q, mixed_ + uint64_t(T - 1) * H, act_q8_, H);
        gemv_q8_0_soa_q8_g_sel(q, act_q8_, lmh_q8.qs, lmh_q8.d,
                               logits_out ? logits_out : logits_, H, cfg_.vocab);
    } else {
        gemv_fp16(q, mixed_ + uint64_t(T - 1) * H, lm_head,
                  logits_out ? logits_out : logits_, H, cfg_.vocab);
    }
    q.wait();
    return {};
}

// ============================ P4 B17: row batching ===========================
// One pass over the stage's blocks for G lanes' 1-row steps (header: forward_rows). Every shared op below is the row-exact
// twin of what run_block runs at T == 1 on the default decode route (rows_off_reason refuses any other route); every
// per-lane op is run_block's T == 1 call on that lane's buffers at row i's offsets. run_block itself is untouched.

Qwen4ExpModel::LaneRef Qwen4ExpModel::lane_ref(uint32_t lane) noexcept {
    LaneRef r;
    if (lane == lane_) {
        r.kv = &kv_; r.dn = &dn_; r.idx_kcache = idx_kcache_; r.blk_keys = blk_keys_; r.blk_done = &blk_done_;
        r.ple_conv = ple_conv_state_; r.ple_hist = &ple_hist_; r.max_ctx = max_ctx_;
        r.vision = mrope_n_ != 0 || !vis_spans_.empty();
        r.mrope_delta = mrope_delta_; r.mrope_n = mrope_n_;
    } else {
        LaneState& s = lanes_[lane];
        r.kv = &s.kv; r.dn = &s.dn; r.idx_kcache = s.idx_kcache; r.blk_keys = s.blk_keys; r.blk_done = &s.blk_done;
        r.ple_conv = s.ple_conv_state; r.ple_hist = &s.ple_hist; r.max_ctx = s.max_ctx;
        r.vision = s.mrope_n != 0 || !s.vis_spans.empty();
        r.mrope_delta = s.mrope_delta; r.mrope_n = s.mrope_n;
    }
    return r;
}

uint32_t Qwen4ExpModel::rows_max() const noexcept {
    return q4e_rows_max_group(ecache_usable_, cfg_.n_experts_used);
}

std::string Qwen4ExpModel::rows_off_reason() const {
    Q4eRowsRoute r;
    r.dense_q8 = qwen4exp_dense_q8();
    r.a16 = dense_a16();
    r.smallk = std::getenv("IE_GEMV_SMALLK") != nullptr;
    { const char* v = std::getenv("IE_Q4E_DECODE_GROUPED"); r.decode_grouped = !(v && v[0] == '0'); }
    for (const char* n : {"IE_Q4E_MOE_EXPMAJOR", "IE_Q4E_SV_NO_G1", "IE_Q4E_SV_NO_G2", "IE_Q4E_SV_NO_RED"})
        if (std::getenv(n)) r.moe_alt = true;
    r.tp = bool(tp_sync_) || tp_e_lo_ != 0 || tp_e_hi_ != 0xFFFFFFFFu;
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L)
        if (L < lin_idx_.size() && lin_idx_[L] >= 0 && (layers_[L].qkv_q8.qs == nullptr) != (layers_[L].gate_q8.qs == nullptr))
            r.dn_mixed = true;
    r.n_lanes = n_lanes();
    r.slots_per_layer = ecache_slots_;
    r.top_k = cfg_.n_experts_used;
    r.dense_ffn = cfg_.is_dense_ffn();
    std::string why = q4e_rows_route_refusal(r);
    // (2026-10-23: the MTP head no longer refuses the rows: its state is per lane and forward_rows never touches it; the
    // lanes' rounds run on the per-lane pipe path in spec-verify mode, which forward_rows refuses below)
    if (why.empty() && layer_hi_ == cfg_.n_layers && !rows_logits_) why = "no rows logits buffer";
    if (why.empty() && max_chunk_ < kMaxRows) why = "the workspaces hold " + std::to_string(max_chunk_) + " rows";
    return why;
}

std::string Qwen4ExpModel::forward_rows(const uint32_t* lanes, const int32_t* ids, const uint32_t* pos, uint32_t G,
                                        const float* wide_in_host, float* wide_out_host) {
    const std::string who = "qwen4exp rows: ";
    if (G < 2 || G > kMaxRows || G > rows_max() || G > max_chunk_)
        return who + std::to_string(G) + " rows (2.." + std::to_string(std::min<uint32_t>(rows_max(), kMaxRows)) + " here)";
    if (spec_verify_) return who + "refused in spec-verify mode";
    struct RowsNote {   // IE_Q4E_FWD_STATS
        Qwen4ExpModel* m; uint32_t rows; uint64_t h0, m0; std::chrono::steady_clock::time_point t0;
        ~RowsNote() {
            if (!m) return;
            m->fwd_stat_add(2, rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                            m->ecache_hits + m->ecache_misses - h0 - m0, m->ecache_misses - m0);
        }
    } rows_note{fwd_stats_on_ ? this : nullptr, G, ecache_hits, ecache_misses, std::chrono::steady_clock::now()};
    if (!droute_.empty()) {   // the lanes body routes on the device like the decode body (lanes == decode either way)
        dr_fwd_ = dr_choose(!q4e_dr_host_only() && !tp_sync_);
        if (!dr_fwd_) dr_host_path();
    }
    const bool tail = layer_hi_ == cfg_.n_layers;
    bool own_ple = false;
    for (int32_t l : cfg_.ple_layers)
        if (uint32_t(l) >= layer_lo_ && uint32_t(l) < layer_hi_) own_ple = true;
    if ((layer_lo_ == 0 || own_ple) && !ids) return who + "this stage needs the token ids";
    if (layer_lo_ != 0 && !wide_in_host) return who + "this stage needs the wide input";
    if (!tail && !wide_out_host) return who + "this stage needs a wide output";
    if (tail && (!rows_logits_ || (!lm_head && !lmh_q8.qs))) return who + "no rows logits / head on the tail stage";
    LaneRef lr[kMaxRows];
    for (uint32_t i = 0; i < G; ++i) {
        if (lanes[i] >= n_lanes()) return who + "lane " + std::to_string(lanes[i]) + " of " + std::to_string(n_lanes());
        for (uint32_t j = 0; j < i; ++j)
            if (lanes[j] == lanes[i]) return who + "lane " + std::to_string(lanes[i]) + " twice in one group";
        lr[i] = lane_ref(lanes[i]);
        if (pos[i] == 0) return who + "lane " + std::to_string(lanes[i]) + " at position 0 (a new sequence runs alone)";
        if (pos[i] + 1 > lr[i].max_ctx)
            return who + "lane " + std::to_string(lanes[i]) + ": ctx " + std::to_string(pos[i] + 1) + " > max_ctx " +
                   std::to_string(lr[i].max_ctx);
        // (2026-10-23: a lane with images is fine here: its decode rows rope at pos + delta on all streams, which is what
        // forward_range's rope_imrope3 computes once the streams are equal -- bit-equal to rope_partial; a prompt position
        // (below its M-RoPE table) is not: it never reaches a rows step)
        if (lr[i].vision && pos[i] < lr[i].mrope_n)
            return who + "lane " + std::to_string(lanes[i]) + " at a prompt position of its image table";
    }
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden, D = cfg_.hc_count * H;
    if (ids) q.memcpy(d_tokens_, ids, G * sizeof(int32_t));
    {
        int32_t p[kMaxRows], rp[kMaxRows];
        for (uint32_t i = 0; i < G; ++i) {
            p[i] = int32_t(pos[i]);                                                 // (linear: the QSA mask / top-k)
            rp[i] = lr[i].vision ? int32_t(pos[i]) + lr[i].mrope_delta : int32_t(pos[i]);   // (the rope: + the lane's delta)
        }
        q.memcpy(d_pos_, p, G * sizeof(int32_t));
        q.memcpy(d_rpos_, rp, G * sizeof(int32_t)).wait();
    }
    if (wide_in_host) {
        q.memcpy(wide_, wide_in_host, uint64_t(G) * D * sizeof(float)).wait();
    } else {
        if (!has_embed()) return who + "head stage needs layer 0";
        embed_rows(ids, G);
        qwen4_hc_expand_streams(q, emb_, wide_, G, H, cfg_.hc_count);
    }
    for (uint32_t L = layer_lo_; L < layer_hi_; ++L) {
        run_block_rows(L, G, lr, pos, ids);
        if (!block_err_.empty()) {
            std::string e; e.swap(block_err_);
            return e;
        }
    }
    if (!tail) {
        q.wait();
        q.memcpy(wide_out_host, wide_, uint64_t(G) * D * sizeof(float)).wait();
        return {};
    }
    // Final HC merge in <= 4-row chunks (forward_range's T == 1 call runs the v3 grid; qwen4_hc_mix_v2 switches grids above
    // 4 rows), then the head once over the G rows: the batched int-dot twin of the T == 1 _g GEMV, or F16 rows in <= 8.
    const uint32_t R = cfg_.hc_low_rank;
    for (uint32_t r0 = 0; r0 < G; r0 += 4)
        qwen4_hc_mix_v2(q, wide_ + uint64_t(r0) * D, out_hc_norm, out_hc_down, out_hc_up, nullptr,
                        xn_ws_ + uint64_t(r0) * D, lo_ws_ + uint64_t(r0) * R, mixed_ + uint64_t(r0) * H, nullptr,
                        std::min(4u, G - r0), H, cfg_.hc_count, R, cfg_.rms_eps, {}, hc8_for(out_hc_down));
    const uint32_t V = cfg_.vocab;
    if (qwen4exp_dense_q8() && lmh_q8.qs) {
        quantize_q8_1(q, mixed_, act_q8T_, G * H);
        gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, lmh_q8.qs, lmh_q8.d, rows_logits_, H, V, G);
    } else {
        for (uint32_t r0 = 0; r0 < G; r0 += 8)
            gemv_fp16_rows(q, mixed_ + uint64_t(r0) * H, H, lm_head, rows_logits_ + uint64_t(r0) * V, V, H, V,
                           std::min(8u, G - r0));
    }
    q.wait();
    return {};
}

void Qwen4ExpModel::run_block_rows(uint32_t L, uint32_t G, const LaneRef* lr, const uint32_t* pos, const int32_t* ids) {
    sycl::queue& q = alloc_->queue();
    const uint32_t H = cfg_.hidden, D = cfg_.hc_count * H, R = cfg_.hc_low_rank, HC = cfg_.hc_count;
    const uint32_t SI = cfg_.ssm_inner, SKH = cfg_.ssm_k_heads, SVH = cfg_.ssm_v_heads;
    const uint32_t SHD = cfg_.ssm_state, CC = SI + 2u * SKH * SHD, KW = SKH * SHD;
    const uint32_t HD = cfg_.head_dim, NQ = cfg_.n_q_heads * HD, NKV = cfg_.n_kv_heads * HD;
    const uint32_t EF = cfg_.expert_ffn, SEF = cfg_.shared_expert_ffn;
    const float eps = cfg_.rms_eps;
    const float qscale = 1.0f / std::sqrt(float(SHD));
    const Qwen4ExpLayer& w = layers_[L];
    // Shared projections. Int-dot (a Q8-SoA tensor): quantize_q8_1 over the G rows + gemv_q8_0_soa_q8_batched -- the batched
    // twin of the T == 1 quantize_q8_1 + gemv_q8_0_soa_q8_g (same lane map, same per-lane block order, same sub-group
    // reduce). F16: gemv_fp16_rows in <= 8-row chunks -- the T == 1 kernel's K-slices verbatim per row (above 8 rows
    // gemv_fp16_rows would fall back to per-row gemv_fp16; the chunks keep one kernel family for every row).
    auto q8_rows = [&](const sycl::half* X, const Qwen4ExpLayer::Q8W& Wq, sycl::half* Y, uint32_t K, uint32_t N) {
        quantize_q8_1(q, X, act_q8T_, G * K);
        gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, Wq.qs, Wq.d, Y, K, N, G);
    };
    auto f16_rows = [&](const sycl::half* X, uint32_t K, const sycl::half* W, sycl::half* Y, uint32_t N) {
        for (uint32_t r0 = 0; r0 < G; r0 += 8)
            gemv_fp16_rows(q, X + uint64_t(r0) * K, K, W, Y + uint64_t(r0) * N, N, K, N, std::min(8u, G - r0));
    };
    // HC mix in <= 4-row chunks (qwen4_hc_mix_v2: the v3 grid at T <= 4 -- what T == 1 runs -- and the v2 grid above;
    // the two reassociate the fp32 sums differently).
    auto hc_mix = [&](const float* norm, const sycl::half* down, const sycl::half* up, const float* inject) {
        for (uint32_t r0 = 0; r0 < G; r0 += 4)
            qwen4_hc_mix_v2(q, wide_ + uint64_t(r0) * D, norm, down, up, inject, xn_ws_ + uint64_t(r0) * D,
                            lo_ws_ + uint64_t(r0) * R, mixed_ + uint64_t(r0) * H, inj_ + uint64_t(r0) * HC,
                            std::min(4u, G - r0), H, HC, R, eps, {}, hc8_for(down));
    };

    // ---- PLE (its block's first op): the hash, the history and the conv state are the lane's ----
    if (cfg_.is_ple_layer(L)) {
        PleHashConsts pc{};
        for (int i = 0; i < 3; ++i) pc.M[i] = cfg_.ple_layer_multipliers[i];
        for (int h = 0; h < 16; ++h) { pc.V[h] = cfg_.ple_head_vocab_sizes[h]; pc.O[h] = cfg_.ple_head_offsets[h]; }
        pc.eos = cfg_.ple_eos_token;
        std::vector<uint64_t> rows(uint64_t(G) * 16);
        for (uint32_t i = 0; i < G; ++i) qwen4_ple_hash(pc, ids + i, 1, *lr[i].ple_hist, rows.data() + uint64_t(i) * 16);
        std::vector<float> E(uint64_t(G) * kPleD);
        if (auto e = qwen4_ple_gather(ple_table->data, ple_dt, rows.data(), G, E.data()); !e.empty()) { block_err_ = e; return; }
        std::vector<sycl::half> E16(E.size());
        for (size_t i = 0; i < E.size(); ++i) E16[i] = sycl::half(E[i]);
        q.memcpy(e16_, E16.data(), E16.size() * 2).wait();
        f16_rows(e16_, kPleD, w.ple_key, ple_key_out_, D);
        f16_rows(e16_, kPleD, w.ple_value, ple_v_out_, H);
        for (uint32_t i = 0; i < G; ++i)
            qwen4_ple_layer(q, ple_key_out_ + uint64_t(i) * D, ple_v_out_ + uint64_t(i) * H, wide_ + uint64_t(i) * D,
                            w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv, lr[i].ple_conv, ple_ws_, 1, eps, {}, cfg_.hidden);
    }

    // ---- attn site: HC mix -> token mixer -> HC combine ----
    hc_mix(w.hc_attn_norm, w.hc_attn_down, w.hc_attn_up, w.hc_attn_inject);
    if (lin_idx_[L] >= 0) {
        const uint32_t li = uint32_t(lin_idx_[L]);
        // (rows_off_reason: qkv and gate share a dtype, so the gate's int-dot reuses qkv's quantized rows like T == 1)
        if (w.qkv_q8.qs) q8_rows(mixed_, w.qkv_q8, dn_qkv_, H, CC);
        else             f16_rows(mixed_, H, w.attn_qkv, dn_qkv_, CC);
        for (uint32_t i = 0; i < G; ++i) {
            sycl::half* cst = lr[i].dn->conv_state_ptr() + uint64_t(li) * lr[i].dn->conv_elems_per_layer();
            depthwise_conv1d_causal(q, dn_qkv_ + uint64_t(i) * CC, w.ssm_conv, cst, dn_conv_ + uint64_t(i) * CC, 1, CC,
                                    cfg_.ssm_conv_kernel);
        }
        cast_qkv_split_fp16_to_fp32(q, dn_conv_, dn_qpre_, dn_kpre_, dn_vpre_, G, KW, SI);
        l2_norm_scale(q, dn_qpre_, dn_qpre_, G * SKH, SHD, qscale, 1e-6f);
        l2_norm_scale(q, dn_kpre_, dn_kpre_, G * SKH, SHD, 1.0f, 1e-6f);
        repeat_interleave_heads(q, dn_qpre_, dn_qrep_, G, SKH, SHD, SVH / SKH);
        repeat_interleave_heads(q, dn_kpre_, dn_krep_, G, SKH, SHD, SVH / SKH);
        gemv_fp16_rows_dual(q, mixed_, H, w.ssm_alpha, dn_ab64_, w.ssm_beta, dn_ab64_ + 64, 128, H, 64, G);
        extract_cols(q, dn_ab64_, dn_a48_, G, SVH, 128);
        extract_cols(q, dn_ab64_ + 64, dn_b48_, G, SVH, 128);
        compute_g_beta_h16(q, dn_a48_, dn_b48_, w.ssm_a, w.ssm_dt, dn_g_, dn_beta_, G, SVH);
        for (uint32_t i = 0; i < G; ++i) {
            float* st = lr[i].dn->state_ptr() + uint64_t(li) * lr[i].dn->state_elems_per_layer();
            deltanet_recurrence(q, dn_qrep_ + uint64_t(i) * SI, dn_krep_ + uint64_t(i) * SI, dn_vpre_ + uint64_t(i) * SI,
                                dn_g_ + uint64_t(i) * SVH, dn_beta_ + uint64_t(i) * SVH, st, dn_out_ + uint64_t(i) * SI,
                                1, 1, SVH, SHD, SHD);
        }
        if (w.gate_q8.qs) gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.gate_q8.qs, w.gate_q8.d, dn_z_, H, SI, G);
        else              f16_rows(mixed_, H, w.attn_gate, dn_z_, SI);
        gated_rms_norm(q, dn_out_, dn_z_, w.ssm_norm, dn_gn_, G * SVH, SHD, eps, /*sigmoid_gate=*/true);
        if (w.out_q8.qs) q8_rows(dn_gn_, w.out_q8, blockout_, SI, H);
        else             f16_rows(dn_gn_, SI, w.ssm_out, blockout_, H);
    } else {
        if (w.q_q8.qs) q8_rows(mixed_, w.q_q8, qg_, H, NQ * 2);
        else           f16_rows(mixed_, H, w.attn_q, qg_, NQ * 2);
        f16_rows(mixed_, H, w.attn_k, ak_, NKV);
        f16_rows(mixed_, H, w.attn_v, av_, NKV);
        split_q_gate_per_head(q, qg_, aq_, agate_, G, cfg_.n_q_heads, HD);
        rms_norm_f32w(q, aq_, w.attn_q_norm, aq_, G * cfg_.n_q_heads, HD, eps);
        rms_norm_f32w(q, ak_, w.attn_k_norm, ak_, G * cfg_.n_kv_heads, HD, eps);
        rope_partial(q, aq_, d_rpos_, aq_, G, cfg_.n_q_heads, HD, cfg_.rope_dim, cfg_.rope_theta);
        rope_partial(q, ak_, d_rpos_, ak_, G, cfg_.n_kv_heads, HD, cfg_.rope_dim, cfg_.rope_theta);
        const uint32_t li = uint32_t(full_idx_[L]);
        const uint32_t dense_ok = q4e_dense_ok_override() ? q4e_dense_ok_override() : cfg_.indexer_top_k ? cfg_.indexer_top_k + 3 : UINT32_MAX;
        const uint32_t IHD = cfg_.indexer_head_dim;
        const uint32_t IQW = cfg_.indexer_n_heads * IHD;
        if (cfg_.indexer_top_k) {
            f16_rows(mixed_, H, w.idx_q_proj, idx_q_, IQW);
            f16_rows(mixed_, H, w.idx_k_proj, idx_kraw_, IHD);
            rms_norm_f32w(q, idx_q_, w.idx_q_norm, idx_q_, G * cfg_.indexer_n_heads, IHD, eps);
            rope_partial(q, idx_q_, d_rpos_, idx_q_, G, cfg_.indexer_n_heads, IHD, cfg_.rope_dim, cfg_.rope_theta);
            for (uint32_t i = 0; i < G; ++i) {   // the lane's raw key at its position, its complete blocks pooled once
                const uint32_t mc = lr[i].max_ctx;
                q.memcpy(lr[i].idx_kcache + (uint64_t(li) * mc + pos[i]) * IHD, idx_kraw_ + uint64_t(i) * IHD,
                         uint64_t(IHD) * sizeof(sycl::half));
                const uint32_t nb_tot = (pos[i] + 1) / 4;
                uint32_t& bd = (*lr[i].blk_done)[li];
                if (nb_tot > bd) {
                    qsa_pool_norm_rope(q, lr[i].idx_kcache + uint64_t(li) * mc * IHD, w.idx_k_norm,
                                       lr[i].blk_keys + uint64_t(li) * (mc / 4) * IHD, bd, nb_tot - bd, cfg_.rope_theta, eps);
                    bd = nb_tot;
                }
            }
        }
        for (uint32_t i = 0; i < G; ++i) {   // attention on the lane's KV (run_block's T == 1 calls at row i)
            KvCache& kv = *lr[i].kv;
            const uint32_t mc = lr[i].max_ctx, p = pos[i];
            const uint64_t per_layer_kv = uint64_t(cfg_.n_kv_heads) * mc * HD;
            sycl::half* kc = kv.k_ptr() + per_layer_kv * li;
            sycl::half* vc = kv.v_ptr() + per_layer_kv * li;
            const sycl::half* qi = aq_ + uint64_t(i) * NQ;
            sycl::half* oi = attn_out_ + uint64_t(i) * NQ;
            if (p + 1 <= dense_ok) {
                full_attention(q, qi, ak_ + uint64_t(i) * NKV, av_ + uint64_t(i) * NKV, kc, vc, oi, 1, p,
                               cfg_.n_q_heads, cfg_.n_kv_heads, HD, mc);
            } else {
                kv.append(q, li, p, 1, ak_ + uint64_t(i) * NKV, av_ + uint64_t(i) * NKV);
                const uint32_t kblk = cfg_.indexer_top_k / 4;
                const uint32_t n_vis = (p + 1) / 4;
                const bool select = n_vis > kblk;
                if (select) {
                    qsa_score(q, idx_q_ + uint64_t(i) * IQW, lr[i].blk_keys + uint64_t(li) * (mc / 4) * IHD, qsa_scores_,
                              n_vis);
                    ds4_indexer_topk(q, qsa_scores_, d_pos_ + i, qsa_blk_sel_, 1, n_vis, kblk, /*compress_rate=*/4);
                }
                qsa_expand_sel(q, select ? qsa_blk_sel_ : nullptr, kblk, int32_t(p), qsa_sel_, qsa_nsel_);
                if (q4e_qsa_fused1()) {   // through the selection (see the block's T=1 site): bit-identical, no gather
                    qsa_attend_fused_grp(q, qi, kc, vc, qsa_sel_, qsa_sel_cap_, qsa_nsel_, oi, qsa_part_,
                                         cfg_.n_q_heads, cfg_.n_kv_heads, HD, mc, 1);
                } else {
                    qsa_gather_n(q, kc, vc, qsa_gk_, qsa_gv_, qsa_sel_, qsa_nsel_, qsa_sel_cap_, cfg_.n_kv_heads, HD, mc,
                                 qsa_sel_cap_);
                    qsa_attend_splitk(q, qi, qsa_gk_, qsa_gv_, qsa_nsel_, oi, qsa_part_, cfg_.n_q_heads, cfg_.n_kv_heads, HD,
                                      qsa_sel_cap_);
                }
            }
            kv.set_length(li, p + 1);
        }
        sigmoid_gate(q, attn_out_, agate_, attn_out_, uint64_t(G) * NQ);
        if (w.attnout_q8.qs) q8_rows(attn_out_, w.attnout_q8, blockout_, NQ, H);
        else                 f16_rows(attn_out_, NQ, w.attn_output, blockout_, H);
    }
    qwen4_hc_combine(q, wide_, blockout_, inj_, G, H, HC);

    // ---- ffn site: HC mix -> MoE (+ shared expert) -> HC combine ----
    hc_mix(w.hc_ffn_norm, w.hc_ffn_down, w.hc_ffn_up, w.hc_ffn_inject);
    // The grouped MoE body: run_block's sv || dg1 branch (the SAME code the T == 1 decode runs, IE_Q4E_DECODE_GROUPED) at
    // T = G, without the parity capture, the bisect switches and verify expert parallelism (rows_off_reason refuses those).
    // A COPY, not a hoist: run_block stays byte for byte. The expert union fits the cache (G <= rows_max()).
    {
        const uint32_t NU = cfg_.n_experts_used;
        ECache& ec = ecache_[L];
        const uint64_t ec_since = ecache_clock_;   // (IE_Q4E_ECACHE_SLRU: the slots stamped after this are this forward's)
        trace_mark(L, G);
        // (IE_Q4E_HITS_FIRST, as run_block: a miss's copies listed, submitted after the cached experts' launches)
        std::vector<std::pair<uint32_t, uint32_t>>* defer_fills = nullptr;   // (expert, slot)
        auto fill_slot = [&](sycl::queue& uq, uint32_t e, uint32_t v) {
                uint8_t* dst = static_cast<uint8_t*>(ec.base) + uint64_t(v) * ec.slot_bytes;
                auto srcp = [&](const Qwen4ExpLayer::BankView& bv) {
                    return bv.raw ? bv.raw + uint64_t(e) * bv.slice_bytes
                                  : reinterpret_cast<const uint8_t*>(bv.f16) + uint64_t(e) * bv.slice_bytes;
                };
                if (up_entry_bytes_) {   // 2026-11-02: through the pinned ring (the header note), one DMA a slot
                    uint8_t* st = up_ring_[up_next_];
                    sycl::event& ev = up_ev_[up_next_];
                    up_next_ = (up_next_ + 1) % up_ring_.size();
                    ev.wait();   // the DMA that last read this entry (long done with 32 entries ahead of it)
                    std::memcpy(st + ec.gate_off, srcp(w.gate_bv), w.gate_bv.slice_bytes);
                    std::memcpy(st + ec.up_off,   srcp(w.up_bv),   w.up_bv.slice_bytes);
                    std::memcpy(st + ec.down_off, srcp(w.down_bv), w.down_bv.slice_bytes);
                    ev = uq.memcpy(dst, st, ec.slot_bytes);
                } else {   // the direct copies (IE_Q4E_PINNED_UPLOADS=0, or no ring)
                    uq.memcpy(dst + ec.gate_off, srcp(w.gate_bv), w.gate_bv.slice_bytes);
                    uq.memcpy(dst + ec.up_off,   srcp(w.up_bv),   w.up_bv.slice_bytes);
                    uq.memcpy(dst + ec.down_off, srcp(w.down_bv), w.down_bv.slice_bytes);
                }
        };
        auto ensure_slot_on = [&](sycl::queue& uq, uint32_t e) -> uint8_t* {
            int32_t sl = ec.slot_of[e];
            trace_pick(L, e);
            if (sl >= 0) { ++ecache_hits; ecache_use(ec, uint32_t(sl)); } else ++ecache_misses;
            if (sl < 0) {
                const uint32_t v = ecache_victim(ec, ec_since);
                if (ec.expert_in[v] >= 0) { ec.slot_of[ec.expert_in[v]] = -1; ++ecache_evictions; }
                ec.expert_in[v] = int32_t(e);
                ec.slot_of[e]   = int16_t(v);
                sl = int32_t(v);
                if (defer_fills) defer_fills->emplace_back(e, v); else fill_slot(uq, e, v);
            }
            ec.last_use[uint32_t(sl)] = ++ecache_clock_;
            if (!expert_pin_.empty() && expert_pin_[uint64_t(L) * cfg_.n_experts + e]) ec.last_use[uint32_t(sl)] = UINT64_MAX - 2;   // the pin set
            return static_cast<uint8_t*>(ec.base) + uint64_t(sl) * ec.slot_bytes;
        };
        std::vector<float> rout32(cfg_.n_experts);
        f16_rows(mixed_, H, w.ffn_gate_inp, router_all_, cfg_.n_experts);
        sycl::half* r16 = h_router16_;   // pinned [16, n_experts]
        // 2026-11-08 (IE_Q4E_HOIST_SHEXP): the router copy is enqueued, the routing-independent work (the shared expert, its
        // gate, the MoE activation quantization) is queued behind it, THEN the host waits -- the GPU runs that work during
        // the host's routing bubble (see the verify body for the race argument; =0 waits first)
        DevRoute* drt = (dr_fwd_ && L < droute_.size() && droute_[L].ok) ? &droute_[L] : nullptr;   // as run_block
        sycl::event route_ev;
        if (drt) {
            if (!drt->fill_ev.empty()) dr_map_layer(*drt, ec, q);
            qwen4_route_jobs_dev(q, router_all_, G, cfg_.n_experts, NU, drt->slot_of, ecache_slots_, moe_tok_idx_,
                                 3u * 16 * NU, 3u * 16 * NU + 16, drt->ids);
            q.memcpy(drt->h_ids, drt->ids, uint64_t(G) * NU * sizeof(int32_t));
            drt->pend_T = G;
        } else {
            route_ev = q4e_copy_u16(q, r16, router_all_, uint64_t(G) * cfg_.n_experts);
        }
        const uint8_t* const* stab  = drt ? drt->tab : nullptr;
        const uint8_t* const* stabd = drt ? drt->tab + 2 : nullptr;
        std::chrono::steady_clock::time_point trw1;
        auto wait_route = [&] {
            const auto trw0 = std::chrono::steady_clock::now();
            if (!drt) route_ev.wait();
            trw1 = std::chrono::steady_clock::now();
            t_route_wait += std::chrono::duration<double>(trw1 - trw0).count();
        };
        const bool hoist = q4e_hoist_shexp();
        if (!hoist) wait_route();
        const bool gate_q8  = w.gate_bv.raw != nullptr && !w.gate_bv.kq;   // per-piece bank dispatch (the mixed-bank layers)
        const bool down_q51 = w.down_bv.raw != nullptr && !w.down_bv.kq;
        const bool gate_kq8 = w.gate_bv.kq && q4e_kq_intdot() && qwen4_bank_has_q8dot(w.gate_bv.kind);   // the int-dot A8 variant
        const auto tms0 = std::chrono::steady_clock::now();
        // shared expert first (its kernels run while the host waits for the router copy; the misses then stream on copyq_)
        if (w.shg_q8.qs) {
            quantize_q8_1(q, mixed_, act_q8T_, G * H);
            if (q4e_fused_shexp()) {   // gate + up in one launch, swiglu + the h quantization in one (see q4e_fused_shexp)
                gemv_q8_0_soa_q8_batched_dual_sel(q, act_q8T_, w.shg_q8.qs, w.shg_q8.d, moe_gT_,
                                                  w.shu_q8.qs, w.shu_q8.d, moe_uT_, H, SEF, G);
                swiglu_quant_q8_1(q, moe_gT_, moe_uT_, nullptr, act_q8T_, G * SEF);
            } else {
                gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.shg_q8.qs, w.shg_q8.d, moe_gT_, H, SEF, G);
                gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.shu_q8.qs, w.shu_q8.d, moe_uT_, H, SEF, G);
                swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(G) * SEF);
                quantize_q8_1(q, moe_hT_, act_q8T_, G * SEF);
            }
            gemv_q8_0_soa_q8_batched_sel(q, act_q8T_, w.shd_q8.qs, w.shd_q8.d, xg16_, SEF, H, G);
        } else {
            f16_rows(mixed_, H, w.ffn_gate_shexp, moe_gT_, SEF);
            f16_rows(mixed_, H, w.ffn_up_shexp, moe_uT_, SEF);
            swiglu(q, moe_gT_, moe_uT_, moe_hT_, uint64_t(G) * SEF);
            f16_rows(moe_hT_, SEF, w.ffn_down_shexp, xg16_, H);
        }
        gemv_fp16_dotrows(q, mixed_, H, w.ffn_gate_inp_shexp, sgateT_, H, G);
        if (gate_q8 || gate_kq8) quantize_q8_1s(q, mixed_, act_q8sT_, uint64_t(G) * H);
        t_moe_submit += std::chrono::duration<double>(std::chrono::steady_clock::now() - tms0).count();
        if (hoist) wait_route();
        std::vector<std::vector<std::pair<uint32_t, float>>> tk(G);
        for (uint32_t vt = 0; vt < G && !drt; ++vt) {
            if (!droute_.empty()) {   // device routing on: the device's numerics (as run_block)
                q4e_route_host_pairs(r16 + uint64_t(vt) * cfg_.n_experts, cfg_.n_experts, NU, tk[vt]);
                hist_add(L, tk[vt]);
                continue;
            }
            for (uint32_t e = 0; e < cfg_.n_experts; ++e) rout32[e] = float(r16[uint64_t(vt) * cfg_.n_experts + e]);
            route_from_logits(rout32.data(), cfg_.n_experts, NU, tk[vt]);
            hist_add(L, tk[vt]);
        }
        t_route_host += std::chrono::duration<double>(std::chrono::steady_clock::now() - trw1).count();
        const auto tms1 = std::chrono::steady_clock::now();
        if (!drt) {
            std::vector<char> seen(cfg_.n_experts, 0);
            uint32_t uni = 0;
            for (uint32_t vt = 0; vt < G; ++vt)
                for (const auto& pr : tk[vt])
                    if (!seen[pr.first]) { seen[pr.first] = 1; ++uni; }
            if (uni > ecache_usable_) {
                block_err_ = "qwen4exp rows: expert union " + std::to_string(uni) + " > ecache slots " +
                             std::to_string(ecache_usable_) + " (layer " + std::to_string(L) + ")";
                return;
            }
        }
        const uint64_t misses_before = ecache_misses;
        std::vector<int16_t> slot_of(cfg_.n_experts, -1);
        uint32_t P = drt ? G * NU : 0;
        const uint32_t W0 = 3u * 16 * NU + 16;   // the pick weights behind the pick table: one H2D copy a layer
        float* hw = reinterpret_cast<float*>(h_tok_idx_ + W0);
        // IE_Q4E_HITS_FIRST (run_block's note): the cached experts' jobs first in the table and launched before the barrier
        // behind the miss fills; the filled experts' jobs after it.
        std::vector<int32_t> miss_jobs;
        std::vector<char> miss_e;
        std::vector<std::pair<uint32_t, uint32_t>> fills;
        const bool hits_first = q4e_hits_first() && !drt && copyq_;
        if (hits_first) { miss_e.assign(cfg_.n_experts, 0); defer_fills = &fills; }
        for (uint32_t vt = 0; vt < G && !drt; ++vt) {
            h_tok_idx_[3u * 16 * NU + vt] = int32_t(tk[vt].size());
            for (uint32_t k = 0; k < uint32_t(tk[vt].size()); ++k) {
                const uint32_t e = tk[vt][k].first;
                hw[vt * NU + k] = tk[vt][k].second;
                if (slot_of[e] < 0) {
                    const uint64_t m0 = ecache_misses;
                    slot_of[e] = int16_t((ensure_slot_on(copyq_ ? *copyq_ : q, e) - static_cast<uint8_t*>(ec.base)) /
                                         ec.slot_bytes);
                    if (hits_first && ecache_misses != m0) miss_e[e] = 1;
                }
                if (hits_first && miss_e[e]) {
                    miss_jobs.insert(miss_jobs.end(), {int32_t(vt), int32_t(slot_of[e]), int32_t(vt * NU + k)});
                    continue;
                }
                h_tok_idx_[3u * P + 0] = int32_t(vt);
                h_tok_idx_[3u * P + 1] = int32_t(slot_of[e]);
                h_tok_idx_[3u * P + 2] = int32_t(vt * NU + k);
                ++P;
            }
        }
        defer_fills = nullptr;
        const uint32_t P_hit = P;
        for (size_t i = 0; i < miss_jobs.size(); i += 3, ++P) {
            h_tok_idx_[3u * P + 0] = miss_jobs[i];
            h_tok_idx_[3u * P + 1] = miss_jobs[i + 1];
            h_tok_idx_[3u * P + 2] = miss_jobs[i + 2];
        }
        const bool split = hits_first && P_hit != 0 && P_hit != P;
        if (!split) { for (auto& f : fills) fill_slot(*copyq_, f.first, f.second); fills.clear(); }
        auto fills_barrier = [&] {   // q waits for the copyq_ fills (q drained at the router wait)
            if (misses_before != ecache_misses && copyq_) q.ext_oneapi_submit_barrier({copyq_->ext_oneapi_submit_barrier()});
        };
        if (!split) fills_barrier();
        if (!drt) q4e_copy_u32(q, moe_tok_idx_, h_tok_idx_, W0 + uint64_t(G) * NU);
        auto run_jobs = [&](uint32_t j0, uint32_t jn) {   // the routed experts' kernels over the jobs [j0, j0 + jn)
            const int32_t* jt = moe_tok_idx_ + 3u * j0;
            sycl::half* jh = moe_hT_ + uint64_t(j0) * EF;
            sycl::half* jg = moe_gT_ + uint64_t(j0) * EF;
            sycl::half* ju = moe_uT_ + uint64_t(j0) * EF;
            bool sw_done = false;   // the fused-epilogue kernels write jh themselves (IE_Q4E_FUSED_SWIGLU)
            if (gate_kq8 && q4e_fused_swiglu()) {   // raw Q5_K / Q6_K gate/up banks: the int-dot A8 kernel, swiglu fused
                qwen4_bank_gemv_grouped_dual_q8s_swiglu(q, w.gate_bv.kind, act_q8sT_, static_cast<const uint8_t*>(ec.base),
                                                        ec.slot_bytes, ec.gate_off, ec.up_off, jt, jh, H, EF, jn,
                                                        {}, stab);
                sw_done = true;
            } else if (gate_kq8) {   // raw Q5_K / Q6_K gate/up banks through the int-dot A8 kernel (IE_Q4E_KQ_INTDOT=1)
                qwen4_bank_gemv_grouped_dual_q8s(q, w.gate_bv.kind, act_q8sT_, static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                                                 ec.gate_off, ec.up_off, jt, jg, ju, H, EF, jn, {}, stab);
            } else if (w.gate_bv.kq && q4e_fused_swiglu()) {   // raw Q8_0 / Q5_K / Q6_K gate/up banks: A16 dual, swiglu fused
                qwen4_bank_gemv_grouped_dual_swiglu(q, w.gate_bv.kind, mixed_, static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                                                    ec.gate_off, ec.up_off, jt, jh, H, EF, jn, {}, stab);
                sw_done = true;
            } else if (w.gate_bv.kq) {   // raw Q8_0 / Q5_K / Q6_K gate/up banks: the A16 grouped dual kernel
                qwen4_bank_gemv_grouped_dual(q, w.gate_bv.kind, mixed_, static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                                             ec.gate_off, ec.up_off, jt, jg, ju, H, EF, jn, {}, stab);
            } else if (!gate_q8) {   // F16 gate/up banks (dequantized at load): the per-pick decode leaves
                for (uint32_t pk = 0; pk < jn; ++pk) {
                    const uint32_t vt = uint32_t(h_tok_idx_[3u * (j0 + pk) + 0]);
                    const uint8_t* slot = static_cast<uint8_t*>(ec.base) + uint64_t(h_tok_idx_[3u * (j0 + pk) + 1]) * ec.slot_bytes;
                    const sycl::half* x = mixed_ + uint64_t(vt) * H;
                    gemv_fp16(q, x, reinterpret_cast<const sycl::half*>(slot + ec.gate_off), jg + uint64_t(pk) * EF, H, EF);
                    gemv_fp16(q, x, reinterpret_cast<const sycl::half*>(slot + ec.up_off), ju + uint64_t(pk) * EF, H, EF);
                }
            } else if (q4e_fused_swiglu()) {
                gemv_q4_K_q8s_grouped_dual_swiglu(q, act_q8sT_, static_cast<const uint8_t*>(ec.base), ec.slot_bytes, ec.gate_off,
                                                  ec.up_off, jt, jh, H, EF, jn, {}, stab);
                sw_done = true;
            } else {
                gemv_q4_K_q8s_grouped_dual(q, act_q8sT_, static_cast<const uint8_t*>(ec.base), ec.slot_bytes, ec.gate_off,
                                           ec.up_off, jt, jg, ju, H, EF, jn, {}, stab);
            }
            if (!sw_done) swiglu(q, jg, ju, jh, uint64_t(jn) * EF);
            if (w.down_bv.kq) {   // raw Q8_0 / Q5_0 / Q4_0 down bank: the A16 grouped kernel
                qwen4_bank_gemv_grouped(q, w.down_bv.kind, jh, static_cast<const uint8_t*>(ec.base), ec.slot_bytes,
                                        ec.down_off, jt, moe_yT_, H, EF, H, jn, {}, stabd);
            } else if (!down_q51) {
                for (uint32_t pk = 0; pk < jn; ++pk) {
                    const uint8_t* slot = static_cast<uint8_t*>(ec.base) + uint64_t(h_tok_idx_[3u * (j0 + pk) + 1]) * ec.slot_bytes;
                    gemv_fp16(q, jh + uint64_t(pk) * EF, reinterpret_cast<const sycl::half*>(slot + ec.down_off),
                              moe_yT_ + uint64_t(h_tok_idx_[3u * (j0 + pk) + 2]) * H, EF, H);
                }
            } else {
                gemv_q5_1_grouped(q, jh, static_cast<const uint8_t*>(ec.base), ec.slot_bytes, ec.down_off, jt,
                                  moe_yT_, H, EF, H, jn, {}, stabd);
            }
        };
        if (split) {
            run_jobs(0, P_hit);
            for (auto& f : fills) fill_slot(*copyq_, f.first, f.second);
            fills_barrier();
            run_jobs(P_hit, P - P_hit);
        } else run_jobs(0, P);
        if (q4e_fused_reduce()) {   // the ordered reduce + the shared expert's gated add + the f16 cast, one launch (see the
                                    // verify body); each row's picks in k order (the decode body's fp32 add chain)
            const float* wtab = reinterpret_cast<const float*>(moe_tok_idx_ + W0);
            const int32_t* cnt = moe_tok_idx_ + 3u * 16 * NU;
            const sycl::half* ys = moe_yT_;
            const sycl::half* shy = xg16_;
            const sycl::half* sg = sgateT_;
            float* acc = moe_accT_;
            sycl::half* out16 = blockout_;
            const uint32_t NU_ = NU, H_ = H;
            q.parallel_for(sycl::range<1>(uint64_t(G) * H), [=](sycl::id<1> i) {
                const uint32_t vt = uint32_t(i / H_);
                const uint32_t hh = uint32_t(i % H_);
                float a = 0.f;
                const int32_t nk = cnt[vt];
                for (int32_t k = 0; k < nk; ++k)
                    a += wtab[vt * NU_ + uint32_t(k)] * float(ys[(uint64_t(vt) * NU_ + uint32_t(k)) * H_ + hh]);
                const float sv = float(sg[vt]);
                a += (1.f / (1.f + sycl::exp(-sv))) * float(shy[i]);
                acc[i] = a;
                out16[i] = sycl::half(a);
            });
        } else {   // ordered reduce: each row's picks in k order (the decode body's fp32 add chain)
            const float* wtab = reinterpret_cast<const float*>(moe_tok_idx_ + W0);
            const int32_t* cnt = moe_tok_idx_ + 3u * 16 * NU;
            const sycl::half* ys = moe_yT_;
            float* acc = moe_accT_;
            const uint32_t NU_ = NU, H_ = H;
            q.parallel_for(sycl::range<1>(uint64_t(G) * H), [=](sycl::id<1> i) {
                const uint32_t vt = uint32_t(i / H_);
                const uint32_t hh = uint32_t(i % H_);
                float a = 0.f;
                const int32_t nk = cnt[vt];
                for (int32_t k = 0; k < nk; ++k)
                    a += wtab[vt * NU_ + uint32_t(k)] * float(ys[(uint64_t(vt) * NU_ + uint32_t(k)) * H_ + hh]);
                acc[i] = a;
            });
        }
        t_moe_submit += std::chrono::duration<double>(std::chrono::steady_clock::now() - tms1).count();
        if (!q4e_fused_reduce()) {
            for (uint32_t vt = 0; vt < G; ++vt)
                sigmoid_scalar_axpy(q, moe_accT_ + uint64_t(vt) * H, xg16_ + uint64_t(vt) * H, sgateT_ + vt, H);
            cast_f32_to_f16(q, moe_accT_, blockout_, G * H);
        }
    }
    qwen4_hc_combine(q, wide_, blockout_, inj_, G, H, HC);
}

}  // namespace ie
