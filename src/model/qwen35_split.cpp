// src/model/qwen35_split.cpp — Qwen3.6-27B (`kQwen35Dense`) multi-GPU layer-split.
// See header. ADDITIVE: mirrors the 80B fleet scaffold (qwen3next.cpp) with the
// validated single-GPU 27B per-layer math (qwen35_dense.cpp) lifted verbatim into
// a device-by-device loop. The single-GPU Qwen35DenseModel is NEVER edited.

#include "ie/qwen35_split.hpp"

#include "ie/dequant.hpp"
#include "ie/gemv_q8_exact_xmx.hpp"
#include "ie/decode_prof.hpp"      // P4 B22: IE_DECODE_PROF per-token decode breakdown
#include "ie/gemv_q8_soa_v2.hpp"   // P4 B37: the v2 int-dot GEMV selectors
#include "ie/kernel_profiler.hpp"   // ie::ps (named-kernel submit)
#include "ie/ops.hpp"
#include "ie/q35m_lanes.hpp"       // Q35mLaneShape / q35m_lane_bytes / q35m_lanes_fit (P4 B18 lanes)
#include "ie/quant_blocks.hpp"

#include "dense_dispatch.hpp"   // dense::upload<T>, dense::upload_quant_dense_auto, dense::gemv_q/gemv_q_T
#include "q35_xmx_decode.hpp"   // P4 B23: IE_Q35_XMX_DECODE XMX decode attention at long context (default on, =0 off)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <atomic>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <cstring>
#include <string>
#include <vector>

namespace ie {
namespace {

// Process totals at the quantized single-product boundary, not kernel timings.
// No device state/events. Allocate the fixed bins only for a diagnostic launch.
enum class ProjectionLeaf { dp4a, xmx, paired };
struct ProjectionCounts {
    static constexpr size_t shapes = std::size(q27_xmx_shapes);
    struct alignas(64) Card { std::atomic<uint64_t> bins[shapes+1][17][3]{}; } card[2];
    void add(unsigned dev, unsigned k, unsigned n, unsigned t, ProjectionLeaf leaf) {
        if (dev >= 2 || t > 16) return;
        size_t i = 0;
        while (i < shapes && !(q27_xmx_shapes[i].k == k && q27_xmx_shapes[i].n == n)) ++i;
        card[dev].bins[i][t][static_cast<unsigned>(leaf)].fetch_add(1, std::memory_order_relaxed);
    }
    ~ProjectionCounts() {
        std::fprintf(stderr, "[q27-projection] shutdown: submitted TP quantized single products only\n");
        for (unsigned dev = 0; dev < 2; ++dev) {
            uint64_t total = 0;
            for (size_t i = 0; i <= shapes; ++i) for (unsigned t = 0; t <= 16; ++t) {
                const auto& b = card[dev].bins[i][t];
                const auto dp = b[0].load(std::memory_order_relaxed), paired = b[2].load(std::memory_order_relaxed);
                const auto xm = b[1].load(std::memory_order_relaxed) + paired; // preserve historical XMX total
                if (dp || xm) std::fprintf(stderr, "[q27-projection] card=%u shape=%s T=%u dp4a=%llu xmx=%llu paired=%llu\n",
                    dev, i == shapes ? "other" : q27_xmx_shapes[i].name, t,
                    static_cast<unsigned long long>(dp), static_cast<unsigned long long>(xm), static_cast<unsigned long long>(paired));
                total += dp + xm;
            }
            std::fprintf(stderr, "[q27-projection] card=%u total=%llu\n", dev, static_cast<unsigned long long>(total));
        }
    }
};
const auto projection_counts = [] {
    const char* e = std::getenv("IE_QWEN35_ROWS_PROJECTION_STATS");
    return e && !std::strcmp(e, "1") ? std::make_unique<ProjectionCounts>() : nullptr;
}();

DecodeProf g_dp27("27B qwen35split");   // P4 B22 (off unless IE_DECODE_PROF=1)

// IE_QWEN35_PFPROF=1 (P4 B48): where a pipelined prefill's time goes on each card. Every mark waits on the card's
// queue, so the two cards no longer overlap: read it as shares, not as a speed.
struct PfProf27 {
    enum Kind { kExpand, kGemm, kAttn, kDnScan, kDnMisc, kElem, kCount };
    using clk = std::chrono::steady_clock;
    const bool on = std::getenv("IE_QWEN35_PFPROF") != nullptr;
    bool armed[2] = {false, false};
    double ms[2][kCount] = {};
    clk::time_point last[2];
    void start(uint32_t dev, sycl::queue& q) {
        if (!on || dev > 1) return;
        q.wait(); last[dev] = clk::now(); armed[dev] = true;
    }
    void mark(uint32_t dev, sycl::queue& q, Kind k) {
        if (!on || dev > 1 || !armed[dev]) return;
        q.wait();
        const auto n = clk::now();
        ms[dev][k] += std::chrono::duration<double, std::milli>(n - last[dev]).count();
        last[dev] = n;
    }
    void stop(uint32_t dev) { if (dev <= 1) armed[dev] = false; }
    void report(uint32_t tokens) {
        if (!on) return;
        static const char* names[kCount] = {"expand to fp16", "matmul", "attention", "DeltaNet scan", "DeltaNet other",
                                            "norms + elementwise"};
        for (uint32_t dev = 0; dev < 2; ++dev) {
            double tot = 0;
            for (double v : ms[dev]) tot += v;
            std::fprintf(stderr, "[qwen35split PFPROF] card %u: %u tokens, %.1f ms (wait-bracketed)\n", dev, tokens, tot);
            for (int k = 0; k < kCount; ++k)
                std::fprintf(stderr, "  %-20s %9.1f ms  %5.1f%%\n", names[k], ms[dev][k], tot > 0 ? 100.0 * ms[dev][k] / tot : 0.0);
            for (double& v : ms[dev]) v = 0;
        }
    }
};
PfProf27 g_pf27;
#define DPE(DEV, C, ...) do { sycl::event dpe_ = (__VA_ARGS__); if (g_dp27.active()) g_dp27.tag((DEV), dpe_, DecodeProf::C); } while (0)
// 2026-10-21: sgemv's verify route for THIS thread only -- a lane pipe's card stage thread running a lane's MTP round
// (forward_stage_verify) while the other card's thread runs a prefill piece, whose T > 1 sgemv must keep the prefill route
// (the model-wide spec_verify_gemv_ would switch it too).
thread_local bool t_lane_verify = false;
// 2026-11-29: the matrix-engine route of a verify product (s8_rows, from rows_s8_min() rows) is taken in the lanes' GROUPED
// rounds only (forward_stage_verify_rows), where it is checked. One lane's own round reached it at --spec-k 6 or more and
// got wrong rows there (replies cut after a few tokens, 1.01 tokens a round; cause not found).
thread_local bool t_rounds_s8 = false;
struct LaneVerifyScope {
    explicit LaneVerifyScope(bool s8 = false) { t_lane_verify = true; t_rounds_s8 = s8; }
    ~LaneVerifyScope() { t_lane_verify = false; t_rounds_s8 = false; }
};

// 2026-11-21 tensor parallel: one card's half of a GGUF tensor, cut on the host before the usual upload. rows = output
// rows (shape[1]; a 1-D tensor's elements), cols = input columns (shape[0], whole blocks of the tensor's type); {first,
// count} ranges, empty = all. `whole`: the tensor is not cut (both cards hold all of it).
struct TpCut { GgufTensorInfo ti{}; std::vector<uint8_t> buf; bool whole = false; };
using TpRanges = std::vector<std::pair<uint64_t, uint64_t>>;

std::string tp_slice(const GgufTensorInfo* t, const TpRanges& rows, const TpRanges& cols, TpCut& out) {
    const TypeInfo* ti = type_info(t->dtype);
    if (!ti || ti->row_meta_size) return "type " + std::string(type_name(t->dtype)) + " cannot be cut";
    if (t->n_dims != 1 && t->n_dims != 2) return "expected a 1-D or 2-D tensor";
    const bool one_d = t->n_dims == 1;
    const uint64_t be = ti->block_size, bb = ti->block_bytes;
    const uint64_t K = one_d ? 1 : t->shape[0], N = one_d ? t->shape[0] : t->shape[1];
    if (one_d && be != 1) return "a quantized 1-D tensor";
    if (K % be) return "rows are not whole blocks";
    const uint64_t rb = K / be * bb;
    if (rb * N != t->nbytes) return "size does not match its shape";
    const TpRanges R = rows.empty() ? TpRanges{{0, N}} : rows;
    const TpRanges C = cols.empty() ? TpRanges{{0, K}} : cols;
    uint64_t nN = 0, nK = 0;
    for (const auto& [f, n] : R) { if (f + n > N) return "row range past the tensor"; nN += n; }
    for (const auto& [f, n] : C) {
        if (f + n > K) return "column range past the tensor";
        if (f % be || n % be) return "column range off the " + std::to_string(be) + "-element block grid";
        nK += n;
    }
    out.buf.resize(nN * (nK / be * bb));
    uint8_t* o = out.buf.data();
    for (const auto& [f, n] : R)
        for (uint64_t r = f; r < f + n; ++r) {
            const uint8_t* src = t->data + r * rb;
            for (const auto& [cf, cn] : C) { std::memcpy(o, src + cf / be * bb, cn / be * bb); o += cn / be * bb; }
        }
    out.ti = *t;
    if (one_d) out.ti.shape[0] = nN; else { out.ti.shape[0] = nK; out.ti.shape[1] = nN; }
    out.ti.nbytes = out.buf.size();
    out.ti.data = out.buf.data();
    return {};
}

// Card c's half of layer tensor `n` (the header's tensor-parallel note). DeltaNet: card c keeps key heads
// [hk*c, hk*(c+1)) and the value heads that tile them (value head j reads key head j % n_k: the 27B's tiled repeat), so
// its local tiled repeat over its hk key heads reproduces the pairing; the conv channels, gate rows, alpha/beta rows, A,
// dt and the output projection's input columns follow those heads.
std::string tp_cut(const GgufTensorInfo* t, std::string_view n, const Qwen35Config& cfg, uint32_t c, TpCut& out) {
    const DenseConfig& d = cfg.dense;
    const uint64_t HD = d.head_dim, nq = d.n_q_heads / 2, nkv = d.n_kv_heads / 2, Fh = d.ffn / 2;
    const uint64_t SKH = cfg.ssm_n_k_heads, hk = SKH / 2, SHD = cfg.ssm_state, rep = cfg.ssm_n_v_heads / SKH;
    const uint64_t VHD = cfg.ssm_inner / cfg.ssm_n_v_heads;
    TpRanges vh, vch;   // value heads; their channels
    for (uint64_t r = 0; r < rep; ++r) { vh.push_back({SKH * r + hk * c, hk}); vch.push_back({(SKH * r + hk * c) * VHD, hk * VHD}); }
    if (n == "attn_qkv.weight" || n == "ssm_conv1d.weight") {   // [q: SKH*SHD | k: SKH*SHD | v: SI]
        TpRanges r{{hk * c * SHD, hk * SHD}, {SKH * SHD + hk * c * SHD, hk * SHD}};
        for (const auto& [f, k] : vch) r.push_back({2 * SKH * SHD + f, k});
        return tp_slice(t, r, {}, out);
    }
    if (n == "attn_gate.weight") return tp_slice(t, vch, {}, out);
    if (n == "ssm_alpha.weight" || n == "ssm_beta.weight" || n == "ssm_a" || n == "ssm_dt.bias") return tp_slice(t, vh, {}, out);
    if (n == "ssm_out.weight") return tp_slice(t, {}, vch, out);
    if (n == "attn_q.weight") return tp_slice(t, {{c * nq * 2 * HD, nq * 2 * HD}}, {}, out);   // per head [q | gate]
    if (n == "attn_k.weight" || n == "attn_v.weight") return tp_slice(t, {{c * nkv * HD, nkv * HD}}, {}, out);
    if (n == "attn_output.weight") return tp_slice(t, {}, {{c * nq * HD, nq * HD}}, out);
    if (n == "ffn_gate.weight" || n == "ffn_up.weight") return tp_slice(t, {{c * Fh, Fh}}, {}, out);
    if (n == "ffn_down.weight") return tp_slice(t, {}, {{c * Fh, Fh}}, out);
    out.whole = true;   // the norms
    return {};
}

// Host-side canonical Q6_K row dequant — mirrors ggml's dequantize_row_q6_K
// (natural element order). COPY of qwen35_dense.cpp:dequant_q6_K_row
// (copy-not-hoist discipline). Load-time only; K % 256 == 0.
static void dequant_q6_K_row(const block_q6_K* blocks, float* out, uint64_t K) {
    const uint64_t nb = K / kQK_K;
    for (uint64_t i = 0; i < nb; ++i) {
        const float    d  = fp16_to_fp32(blocks[i].d);
        const uint8_t* ql = blocks[i].ql;
        const uint8_t* qh = blocks[i].qh;
        const int8_t*  sc = blocks[i].scales;
        float*         y  = out + i * kQK_K;
        for (int half = 0; half < kQK_K; half += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * float(sc[is + 0]) * float(q1);
                y[l + 32] = d * float(sc[is + 2]) * float(q2);
                y[l + 64] = d * float(sc[is + 4]) * float(q3);
                y[l + 96] = d * float(sc[is + 6]) * float(q4);
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

// Natural-order Q4_K row dequant (ggml dequantize_row_q4_K) for the Q4_K-quantized
// ssm_alpha/ssm_beta projections in *-Q4_K_M GGUFs (this split loader previously only
// took F32/Q8_0/Q6_K, so any Q4_K_M qwen35 failed to load on >1 GPU). COPY of
// qwen35_dense.cpp:dequant_q4_K_row (copy-not-hoist discipline). Load-time only; K % 256 == 0.
static void dequant_q4_K_row(const block_q4_K* blocks, float* out, uint64_t K) {
    const uint64_t nb = K / kQK_K;
    for (uint64_t i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32(blocks[i].d);
        const float dmin = fp16_to_fp32(blocks[i].dmin);
        const uint8_t* sc = blocks[i].scales;   // 12B packed 6-bit scales/mins
        const uint8_t* q  = blocks[i].qs;        // 128B 4-bit quants
        float* y = out + i * kQK_K;
        for (int is = 0, j = 0; j < int(kQK_K); j += 64, is += 2) {
            // get_scale_min_k4 for sub-blocks `is` and `is+1`
            uint8_t s1, m1, s2, m2;
            if (is < 4) { s1 = sc[is] & 63; m1 = sc[is + 4] & 63; }
            else { s1 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
                   m1 = (sc[is + 4] >> 4)  | ((sc[is    ] >> 6) << 4); }
            const int k2 = is + 1;
            if (k2 < 4) { s2 = sc[k2] & 63; m2 = sc[k2 + 4] & 63; }
            else { s2 = (sc[k2 + 4] & 0xF) | ((sc[k2 - 4] >> 6) << 4);
                   m2 = (sc[k2 + 4] >> 4)  | ((sc[k2    ] >> 6) << 4); }
            const float d1 = d * float(s1), b1 = dmin * float(m1);
            const float d2 = d * float(s2), b2 = dmin * float(m2);
            for (int l = 0; l < 32; ++l) y[l]      = d1 * float(q[l] & 0xF) - b1;
            for (int l = 0; l < 32; ++l) y[l + 32] = d2 * float(q[l] >> 4)  - b2;
            y += 64; q += 32;
        }
    }
}

// ssm_alpha / ssm_beta projections are F32 (or Q8_0) [K=5120, N=48] in the GGUF
// (ggml shape[0]=K → [N,K] row-major). Transpose to [K,Npad] (cols ≥N zero-padded,
// Npad=64) + cast fp16 so they ride the BATCHED gemm_fp16 path. COPY of
// qwen35_dense.cpp:upload_f32_proj_fp16 (copy-not-hoist discipline).
DenseQuantPtr upload_f32_proj_fp16(DeviceAllocator& alloc, const GgufTensorInfo* t,
                                   std::vector<void*>& owned, std::string& err,
                                   uint32_t Npad) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    if (t->n_dims != 2 || (t->dtype != DType::kF32 && t->dtype != DType::kQ8_0 &&
                           t->dtype != DType::kQ6_K && t->dtype != DType::kQ5_K && t->dtype != DType::kQ4_K)) {
        err = "ssm proj: expected F32, Q8_0, Q6_K, Q5_K, or Q4_K 2-D"; return out;
    }
    const uint64_t K = t->shape[0];   // 5120 (in)
    const uint64_t N = t->shape[1];   // 48   (out)
    if (Npad < N) Npad = uint32_t(N);
    std::vector<sycl::half> staging(K * Npad, sycl::half(0.0f));   // zero-padded cols ≥N
    if (t->dtype == DType::kF32) {
        const float* src = reinterpret_cast<const float*>(t->data);
        for (uint64_t n = 0; n < N; ++n)
            for (uint64_t k = 0; k < K; ++k)
                staging[k * Npad + n] = sycl::half(src[n * K + k]);   // [N,K] → [K,Npad]
    } else if (t->dtype == DType::kQ8_0) {  // dequant on the fly
        const uint64_t bpr = K / 32;
        const auto* blocks = reinterpret_cast<const block_q8_0*>(t->data);
        for (uint64_t n = 0; n < N; ++n)
            for (uint64_t k = 0; k < K; ++k) {
                const block_q8_0& b = blocks[n * bpr + (k >> 5)];
                staging[k * Npad + n] = sycl::half(fp16_to_fp32(b.d) * float(b.qs[k & 31]));
            }
    } else if (t->dtype == DType::kQ6_K) {  // Q6_K: K-quant ssm proj (e.g. *-Q6_K GGUFs). Dequant per row, then transpose.
        if (K % kQK_K != 0) { err = "ssm proj Q6_K: K not a multiple of 256"; return out; }
        const uint64_t bpr = K / kQK_K;
        const auto* blocks = reinterpret_cast<const block_q6_K*>(t->data);
        std::vector<float> row(K);
        for (uint64_t n = 0; n < N; ++n) {
            dequant_q6_K_row(blocks + n * bpr, row.data(), K);
            for (uint64_t k = 0; k < K; ++k)
                staging[k * Npad + n] = sycl::half(row[k]);   // [N,K] → [K,Npad]
        }
    } else if (t->dtype == DType::kQ5_K) {  // Q5_K: the Q5_K_M 27B's ssm proj (P4 B21). ggml's dequant per row, then transpose.
        if (K % kQK_K != 0) { err = "ssm proj Q5_K: K not a multiple of 256"; return out; }
        std::vector<float> row(K);
        for (uint64_t n = 0; n < N; ++n) {
            ie::ref::dequant_q5_K_buffer(static_cast<const uint8_t*>(t->data) + n * (K / kQK_K) * sizeof(block_q5_K), K, row.data());
            for (uint64_t k = 0; k < K; ++k)
                staging[k * Npad + n] = sycl::half(row[k]);   // [N,K] → [K,Npad]
        }
    } else {  // Q4_K: K-quant ssm proj (e.g. *-Q4_K_M GGUFs). Dequant per row, then transpose.
        if (K % kQK_K != 0) { err = "ssm proj Q4_K: K not a multiple of 256"; return out; }
        const uint64_t bpr = K / kQK_K;
        const auto* blocks = reinterpret_cast<const block_q4_K*>(t->data);
        std::vector<float> row(K);
        for (uint64_t n = 0; n < N; ++n) {
            dequant_q4_K_row(blocks + n * bpr, row.data(), K);
            for (uint64_t k = 0; k < K; ++k)
                staging[k * Npad + n] = sycl::half(row[k]);   // [N,K] → [K,Npad]
        }
    }
    void* d = alloc.malloc(K * Npad * sizeof(sycl::half));
    if (!d) { err = "malloc failed (ssm proj)"; return out; }
    alloc.h2d(d, staging.data(), K * Npad * sizeof(sycl::half));
    owned.push_back(d);
    out.p = d; out.dt = DType::kF16;
    return out;
}

// Strided extract: dst[t,h]=src[t,h], src row stride=src_stride. COPY of
// qwen35_dense.cpp:extract_cols (compacts the N-padded [T,64] gemm out → [T,48]).
inline sycl::event extract_cols(sycl::queue& q, const sycl::half* src, sycl::half* dst,
                                uint32_t T, uint32_t nh, uint32_t src_stride) {
    return q.parallel_for(sycl::range<1>(uint64_t(T) * nh), [=](sycl::id<1> i) {
        const uint32_t t = uint32_t(i) / nh, h = uint32_t(i) % nh;
        dst[uint64_t(t) * nh + h] = src[uint64_t(t) * src_stride + h];
    });
}

// Dequant a SoA-Q8_0 weight (qs[n*K+k] int8, d[n*(K/32)+b] fp16) → fp16 Bt[K,N]
// (row-major, B for gemm_fp16: Bt[k*N+n]). Used on prefill so the packed weight
// rides the existing batched gemm. q is the owning card's queue.
//
// 32×32 SLM tile transpose (2026-08-15): the original per-element kernel read qs
// coalesced but WROTE Bt[k*N+n] as 2-byte stores at stride N — one cache-line
// transaction per element, the dominant cost of every prefill chunk (the whole
// weight is re-materialized per chunk). Tiling makes BOTH sides coalesced: reads
// stream 32 consecutive k per row, writes stream 32 consecutive n per row. Same
// per-element math → bit-identical Bt.
inline sycl::event dequant_q8_0_soa_to_Bt(sycl::queue& q, const int8_t* qs,
                                          const uint16_t* d, sycl::half* Bt,
                                          uint32_t K, uint32_t N) {
    const uint32_t bpc = K / 32;
    constexpr uint32_t TS = 32;                       // tile edge
    const uint32_t ntn = (N + TS - 1) / TS, ntk = (K + TS - 1) / TS;
    return ie::ps(q, "dequant_q8_soa_bt", [&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 2> tile(sycl::range<2>(TS, TS + 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(uint64_t(ntn) * 8, uint64_t(ntk) * TS),
                                         sycl::range<2>(8, TS)),
                       [=](sycl::nd_item<2> it) {
            const uint32_t ly = uint32_t(it.get_local_id(0));   // 0..7
            const uint32_t lx = uint32_t(it.get_local_id(1));   // 0..31
            const uint32_t n0 = uint32_t(it.get_group(0)) * TS;
            const uint32_t k0 = uint32_t(it.get_group(1)) * TS;
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r) {                  // read: coalesced along k
                const uint32_t n = n0 + ly + r * 8, k = k0 + lx;
                if (n < N && k < K) {
                    const float dv = float(sycl::bit_cast<sycl::half>(d[uint64_t(n) * bpc + (k >> 5)]));
                    tile[ly + r * 8][lx] = sycl::half(float(qs[uint64_t(n) * K + k]) * dv);
                }
            }
            sycl::group_barrier(it.get_group());
            #pragma unroll
            for (uint32_t r = 0; r < 4; ++r) {                  // write: coalesced along n
                const uint32_t k = k0 + ly + r * 8, n = n0 + lx;
                if (n < N && k < K)
                    Bt[uint64_t(k) * N + n] = tile[lx][ly + r * 8];
            }
        });
    });
}

}  // namespace

Qwen35SplitModel::~Qwen35SplitModel() {
    { std::lock_guard<std::mutex> lk(tp_mu_); tp_quit_ = true; }
    tp_cv_.notify_all();
    if (tp_thr_.joinable()) tp_thr_.join();
    free_all();
}

void Qwen35SplitModel::free_all() {
    if (!fleet_) return;
    free_slot_banks();
    lane_kv_.clear(); lane_dn_.clear();   // (P4 B18 lanes; their logits buffers are in owned_)
    ss_ = SpecStep{};                     // (P4 B48: its checkpoints free through the fleet; its buffers are in owned_)
    long_ck_.clear();
    lmtp_.clear(); lmtp_V_ = 0; lmtp_bytes_.clear();   // (2026-10-21: the lanes' MTP rounds; their head buffers are in owned_)
    vrows_partials_.clear(); vrows_table_.clear();
    rows_partials_.clear(); rows_table_.clear(); rows_partials_floats_ = 0;
    lane_logits_ = rows_logits_ = nullptr;
    for (uint32_t d = 0; d < ws_.size(); ++d) free_ws(d);
    ws_.clear();
    for (uint32_t d = 0; d < owned_.size(); ++d)
        for (void* p : owned_[d]) if (p) fleet_->dev(d).free(p);
    owned_.clear();
    for (uint32_t d = 0; d < prefill_bt_.size(); ++d)   // not in owned_ (re-alloc on grow)
        if (prefill_bt_[d]) fleet_->dev(d).free(prefill_bt_[d]);
    for (uint32_t d = 0; d < prefill_dt_.size(); ++d)
        if (prefill_dt_[d]) fleet_->dev(d).free(prefill_dt_[d]);
    prefill_bt_.clear(); prefill_bt_cap_.clear(); act_q8_.clear();
    prefill_dt_.clear(); prefill_dt_cap_.clear();
    for (auto& s : dn_) s.free_storage();
    for (auto& c : kv_) c.free_storage();
}

std::string Qwen35SplitModel::load(DeviceFleet& fleet, const LayerPlan& plan,
                                   const GgufReader& g, const Qwen35Config& cfg,
                                   uint32_t max_ctx, bool int8_kv) {
    fleet_ = &fleet; plan_ = plan; cfg_ = cfg;
    n_dev_ = plan.n_dev();
    const DenseConfig& d = cfg.dense;

    if (n_dev_ == 0 || plan.dev_of_layer.empty()) return "qwen35split: empty plan";
    if (d.hidden == 0 || d.vocab == 0 || d.n_q_heads == 0 || d.n_kv_heads == 0 ||
        d.ffn == 0)                                return "qwen35split: zero dim";
    if (cfg.ssm_inner == 0 || cfg.ssm_n_v_heads == 0 || cfg.ssm_n_k_heads == 0 ||
        cfg.ssm_state == 0 || cfg.ssm_conv_kernel == 0)
        return "qwen35split: missing ssm dims";

    // oneDNN on the split prefill — DEFAULT ON since the 2026-08-15 A/B (Qwen3.8-27B
    // Q8_0, 2×B70): pp median 94.3 → 167.0 (+77%), long-ctx prompt 194 → 412; decode
    // neutral; PPL gate held. Only became visible after the tiled dequant fix — the
    // old stride-N dequant writes drowned the GEMM (which is why the first A/B was
    // flat). The DEVICE_LOST landmine is FIXED (gemm_onednn.cpp:ctx_for keeps one
    // engine/stream PER device, ie-onednn-multidev-test); the old "small-M MoE"
    // rationale was a copy-paste from the 80B split — THIS FFN is dense SwiGLU at
    // M=T, the regime where oneDNN won 1.65× single-GPU (authority §5 row 2).
    // Opt-out: IE_QWEN35_SPLIT_NO_ONEDNN=1 (kill switch → gemm_fp16+cast).
    dense::prefer_onednn() = std::getenv("IE_QWEN35_SPLIT_NO_ONEDNN") == nullptr;

    owned_.assign(n_dev_, {});
    dev_bytes_.assign(n_dev_, 0);

    char buf[64];
    auto Ttop = [&](const char* n) { return g.find_tensor(n); };
    auto Tl   = [&](uint32_t L, const char* n) {
        std::snprintf(buf, sizeof(buf), "blk.%u.%s", L, n); return g.find_tensor(buf);
    };
    std::string err;

    // Phase 2: build a SplitW from a GGUF matrix weight. Q8_0 → de-interleave AoS
    // block_q8_0 → SoA (int8 qs col-contiguous + raw fp16 d/32-block), kept PACKED
    // (no F16 doubling, bit-exact). Q6_K/Q5_K/Q4_K → the c32 repack (P4 B21, same bits; Q4_K 2026-10-20).
    // Else (F16; the K-quants with IE_QWEN35_SPLIT_KQ=0) → `fp`
    // fallback via the existing auto-upload. `bytes` accumulates the chosen device
    // residency. SplitW is the model's nested type → this lambda lives in load().
    // P4 B21: IE_QWEN35_SPLIT_KQ=0 keeps the old dense fallbacks for Q6_K / Q5_K / Q4_K weights (Q6_K / Q4_K AoS,
    // Q5_K -> F16) for A/B
    static const bool split_kq = [] { const char* v = std::getenv("IE_QWEN35_SPLIT_KQ"); return !v || v[0] != '0'; }();
    static const bool split_iq_q8 = [] { const char* v = std::getenv("IE_QWEN35_IQ_Q8"); return !v || *v != '0'; }();
    auto build_split = [](DeviceAllocator& a, const GgufTensorInfo* t,
                          std::vector<void*>& own, std::string& e, uint64_t& bytes) -> SplitW {
        SplitW w{};
        if (!t) { e = "tensor not found"; return w; }
        if (t->n_dims != 2) { e = "split weight: expected 2-D"; return w; }
        w.K = uint32_t(t->shape[0]); w.N = uint32_t(t->shape[1]);
        if (t->dtype == DType::kQ8_0) {
            const uint32_t K = w.K, N = w.N, bpc = K / 32;
            if (K % 32 != 0) { e = "Q8_0 SoA: K % 32 != 0"; return w; }
            const auto* blocks = reinterpret_cast<const block_q8_0*>(t->data);
            std::vector<int8_t>   qs(uint64_t(N) * K);
            std::vector<uint16_t> dd(uint64_t(N) * bpc);
            for (uint64_t n = 0; n < N; ++n)
                for (uint32_t b = 0; b < bpc; ++b) {
                    const block_q8_0& blk = blocks[n * bpc + b];
                    dd[n * bpc + b] = *reinterpret_cast<const uint16_t*>(&blk.d);
                    for (int i = 0; i < 32; ++i)
                        qs[n * K + uint64_t(b) * 32 + i] = blk.qs[i];
                }
            auto* dqs = static_cast<int8_t*>(a.malloc(qs.size()));
            auto* ddd = static_cast<uint16_t*>(a.malloc(dd.size() * sizeof(uint16_t)));
            if (!dqs || !ddd) { e = "Q8_0 SoA alloc"; return w; }
            own.push_back(dqs); own.push_back(ddd);
            a.h2d(dqs, qs.data(), qs.size());
            a.h2d(ddd, dd.data(), dd.size() * sizeof(uint16_t));
            w.q8_qs = dqs; w.q8_d = ddd;
            bytes += qs.size() + dd.size() * sizeof(uint16_t);
        } else if ((t->dtype == DType::kQ6_K || t->dtype == DType::kQ5_K || t->dtype == DType::kQ4_K) && w.K % 256 == 0 &&
                   split_kq) {
            // P4 B21: the c32 repack (gemv_kq_c32.cpp) -- the K-quant's own bytes, int-dot decode + rows, dequant prefill
            const uint64_t K = w.K, N = w.N;
            const bool q6 = t->dtype == DType::kQ6_K, q4 = t->dtype == DType::kQ4_K;
            // bytes: lo 4 bits/elem; hi Q6 2 bits, Q5 1 bit, Q4 none; sc Q6 int8/16 = Q5/Q4 u16/32; d Q6 fp16/256,
            // Q5/Q4 u32/256
            const uint64_t n_lo = N * K / 2, n_hi = q6 ? N * K / 4 : q4 ? 0 : N * K / 8, n_sc = N * K / 16,
                           n_d = q6 ? N * K / 128 : N * K / 64;
            std::vector<uint8_t> lo(n_lo), hi(n_hi), sc(n_sc), dd(n_d);
            if (q6)      repack_q6_K_to_c32(t->data, w.K, w.N, lo.data(), hi.data(), reinterpret_cast<int8_t*>(sc.data()),
                                            reinterpret_cast<uint16_t*>(dd.data()));
            else if (q4) repack_q4_K_to_c32(t->data, w.K, w.N, lo.data(), reinterpret_cast<uint16_t*>(sc.data()),
                                            reinterpret_cast<uint32_t*>(dd.data()));
            else         repack_q5_K_to_c32(t->data, w.K, w.N, lo.data(), reinterpret_cast<uint32_t*>(hi.data()),
                                            reinterpret_cast<uint16_t*>(sc.data()), reinterpret_cast<uint32_t*>(dd.data()));
            void* p[4] = {a.malloc(n_lo), n_hi ? a.malloc(n_hi) : nullptr, a.malloc(n_sc), a.malloc(n_d)};
            for (void* x : p) if (x) own.push_back(x);   // freed with the model even when one allocation failed
            if (!p[0] || (n_hi && !p[1]) || !p[2] || !p[3]) { e = "K-quant c32 alloc"; return w; }
            a.h2d(p[0], lo.data(), n_lo);   // one copy at a time, as the Q8_0 branch does
            if (n_hi) a.h2d(p[1], hi.data(), n_hi);
            a.h2d(p[2], sc.data(), n_sc);
            a.h2d(p[3], dd.data(), n_d);
            w.kq = t->dtype;
            w.kq_lo = static_cast<uint8_t*>(p[0]); w.kq_hi = p[1]; w.kq_sc = p[2]; w.kq_d = p[3];
            bytes += n_lo + n_hi + n_sc + n_d;
        } else if ((t->dtype == DType::kIQ4_XS || t->dtype == DType::kIQ4_NL) && w.K % 256 == 0 && split_iq_q8) {
            // 2026-11-28: a mixed file's few IQ4 tensors (Unsloth's UD-Q5_K_XL has 10 of them, 0.42 GiB) took the F16
            // fallback, and one F16 projection turned the lanes' rows groups off for the whole model: every lane a
            // card step of its own, 33.6 tok/s together however many requests. They are re-rounded to Q8_0-SoA on the host
            // (one scale per 32 weights, max|x| / 127: the step is 1/16 of a 4-bit code's, so the IQ4 values are kept to
            // well inside their own rounding), which is every fast path the Q8_0 weights have, at 1 byte a weight where
            // the F16 copy took 2. IE_QWEN35_IQ_Q8=0 = the F16 fallback.
            const uint64_t K = w.K, N = w.N, bpc = K / 32, n = N * K;
            std::vector<float> f(n);
            if (t->dtype == DType::kIQ4_XS) ref::dequant_iq4_xs_buffer(t->data, n, f.data());
            else                            ref::dequant_iq4_nl_buffer(t->data, n, f.data());
            std::vector<int8_t> qs(n); std::vector<uint16_t> dd(N * bpc);
            const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::vector<std::thread> pool;
            for (unsigned th = 0; th < nth; ++th)
                pool.emplace_back([&, th] {
                    for (uint64_t b = th; b < N * bpc; b += nth) {
                        const float* x = f.data() + b * 32;
                        float mx = 0.f;
                        for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(x[i]));
                        const sycl::half dh(mx / 127.f);
                        const float d = float(dh), inv = d > 0.f ? 1.f / d : 0.f;
                        dd[b] = sycl::bit_cast<uint16_t>(dh);
                        for (int i = 0; i < 32; ++i)
                            qs[b * 32 + i] = int8_t(std::max(-127, std::min(127, int(std::lrint(x[i] * inv)))));
                    }
                });
            for (auto& th : pool) th.join();
            auto* dqs = static_cast<int8_t*>(a.malloc(qs.size()));
            auto* ddd = static_cast<uint16_t*>(a.malloc(dd.size() * sizeof(uint16_t)));
            if (!dqs || !ddd) { e = "IQ4 -> Q8_0 SoA alloc"; return w; }
            own.push_back(dqs); own.push_back(ddd);
            a.h2d(dqs, qs.data(), qs.size());
            a.h2d(ddd, dd.data(), dd.size() * sizeof(uint16_t));
            w.q8_qs = dqs; w.q8_d = ddd;
            bytes += qs.size() + dd.size() * sizeof(uint16_t);
        } else {
            w.fp = dense::upload_quant_dense_auto(a, t, own, e);
            if (e.empty()) bytes += t->nbytes;
        }
        return w;
    };

    // token_embd → embed_dev (Q4_K/Q6_K/Q8_0 — the cyber model is Q8_0).
    {
        DeviceAllocator& ea = fleet.dev(plan.embed_dev);
        const auto* ti = Ttop("token_embd.weight");
        if (!ti) return "token_embd: not found";
        if (ti->dtype != DType::kQ4_K && ti->dtype != DType::kQ5_K && ti->dtype != DType::kQ6_K && ti->dtype != DType::kQ8_0)
            return std::string("token_embd: unsupported dtype ") +
                   std::string(type_name(ti->dtype)) + " (need Q4_K/Q5_K/Q6_K/Q8_0)";
        token_embd_dtype_ = ti->dtype;
        token_embd_ = dense::upload<void>(ea, ti, owned_[plan.embed_dev], err, ti->dtype);
        if (!err.empty()) return "token_embd: " + err;
        dev_bytes_[plan.embed_dev] += ti->nbytes;
    }
    // output_norm + lm_head → head_dev.
    {
        DeviceAllocator& ha = fleet.dev(plan.head_dev);
        output_norm_ = dense::upload<float>(ha, Ttop("output_norm.weight"),
                                            owned_[plan.head_dev], err, DType::kF32);
        if (!err.empty()) return "output_norm: " + err;
        // lm_head is always a single-vector GEMV (last token) → Q8_0-SoA int-dot
        // when packed. Untied = output.weight; tied = replicate token_embd onto
        // head_dev (a device ptr can't be read from another card).
        const auto* ti = Ttop("output.weight");
        if (!ti) ti = Ttop("token_embd.weight");
        output_ = build_split(ha, ti, owned_[plan.head_dev], err, dev_bytes_[plan.head_dev]);
        if (!err.empty()) return "output: " + err;
    }

    const uint32_t n_layers = cfg.n_transformer_layers();   // 64 (skip trailing NextN/MTP)
    layers_.assign(n_layers, {});
    dn_local_.assign(n_layers, 0);
    kv_local_.assign(n_layers, 0);
    if (tp_) {
        if (n_dev_ != 2) return "tensor parallel: needs exactly two cards (" + std::to_string(n_dev_) + " in the plan)";
        if (!fleet.shared_ctx() || !fleet.p2p())
            return "tensor parallel: the two cards need one shared context with peer access (P2P)";
        if (d.n_q_heads % 2 || d.n_kv_heads % 2 || d.ffn % 2 || cfg.ssm_n_k_heads % 2 ||
            cfg.ssm_n_v_heads % cfg.ssm_n_k_heads || cfg.ssm_inner % cfg.ssm_n_v_heads)
            return "tensor parallel: the head counts / FFN width do not halve";
        tcfg_ = cfg;
        tcfg_.dense.n_q_heads /= 2; tcfg_.dense.n_kv_heads /= 2; tcfg_.dense.ffn /= 2;
        tcfg_.ssm_inner /= 2; tcfg_.ssm_n_k_heads /= 2; tcfg_.ssm_n_v_heads /= 2;
        layers1_.assign(n_layers, {});
        std::fprintf(stderr, "[qwen35split] tensor parallel: every layer on both cards, half of each projection a card "
                             "(attention %u+%u heads, DeltaNet %u+%u key heads, FFN %u+%u), two card-to-card sums a layer\n",
                     tcfg_.dense.n_q_heads, tcfg_.dense.n_q_heads, tcfg_.ssm_n_k_heads, tcfg_.ssm_n_k_heads,
                     tcfg_.dense.ffn, tcfg_.dense.ffn);
    }

    for (uint32_t L = 0; L < n_layers; ++L)
    for (uint32_t tpc = 0; tpc < (tp_ ? 2u : 1u); ++tpc) {
        const uint32_t dev = tp_ ? tpc : plan.dev_of_layer[L];
        DeviceAllocator& a = fleet.dev(dev);
        auto& own = owned_[dev];
        LayerW& w = (tp_ && dev == 1) ? layers1_[L] : layers_[L];
        w.is_linear = cfg.recurrent_layer(L);
        // tensor parallel: this card's half of each tensor (tp_cut), alive until this layer's uploads are done
        std::deque<TpCut> cuts;
        auto TT = [&](const char* n) -> const GgufTensorInfo* {
            const GgufTensorInfo* t = Tl(L, n);
            if (!tp_ || !t) return t;
            cuts.emplace_back();
            if (auto m = tp_cut(t, n, cfg, dev, cuts.back()); !m.empty()) { err = std::string(n) + " (tensor-parallel cut): " + m; return nullptr; }
            return cuts.back().whole ? t : &cuts.back().ti;
        };

        auto LW = [&](const char* n) -> SplitW {
            const GgufTensorInfo* t = TT(n);
            if (!t && !err.empty()) return SplitW{};
            return build_split(a, t, own, err, dev_bytes_[dev]);
        };
        auto F32 = [&](const char* n, float*& dst) -> std::string {
            const auto* ti = TT(n);
            dst = dense::upload<float>(a, ti, own, err, DType::kF32);
            if (!err.empty()) return std::string(n) + ": " + err;
            if (ti) dev_bytes_[dev] += ti->nbytes;
            return {};
        };
        auto layer_err = [&](const char* what) {
            return "layer " + std::to_string(L) + " " + what + ": " + err;
        };

        if (auto m = F32("attn_norm.weight", w.attn_norm); !m.empty())
            return "layer " + std::to_string(L) + " " + m;
        if (auto m = F32("post_attention_norm.weight", w.post_attn_norm); !m.empty())
            return "layer " + std::to_string(L) + " " + m;

        if (w.is_linear) {
            w.attn_qkv  = LW("attn_qkv.weight");  if (!err.empty()) return layer_err("attn_qkv");
            w.attn_gate = LW("attn_gate.weight"); if (!err.empty()) return layer_err("attn_gate");
            if (auto m = F32("ssm_a", w.ssm_a); !m.empty()) return "layer " + std::to_string(L) + " " + m;
            const uint32_t svh_pad = ((cfg.ssm_n_v_heads + 63u) / 64u) * 64u;   // 48 → 64
            w.ssm_alpha = upload_f32_proj_fp16(a, TT("ssm_alpha.weight"), own, err, svh_pad);
            if (!err.empty()) return layer_err("ssm_alpha");
            w.ssm_beta  = upload_f32_proj_fp16(a, TT("ssm_beta.weight"), own, err, svh_pad);
            if (!err.empty()) return layer_err("ssm_beta");
            if (auto m = F32("ssm_dt.bias", w.ssm_dt_bias); !m.empty()) return "layer " + std::to_string(L) + " " + m;
            {   // ssm_conv1d [4, conv_ch] → cast fp16
                const auto* ti = TT("ssm_conv1d.weight");
                if (auto m = F32("ssm_conv1d.weight", w.ssm_conv1d); !m.empty()) return "layer " + std::to_string(L) + " " + m;
                const uint64_t n = ti->nbytes / sizeof(float);
                w.ssm_conv1d_fp16 = static_cast<sycl::half*>(a.malloc(n * sizeof(sycl::half)));
                if (!w.ssm_conv1d_fp16) return layer_err("ssm_conv1d fp16 malloc");
                own.push_back(w.ssm_conv1d_fp16); dev_bytes_[dev] += n * sizeof(sycl::half);
                cast_fp32_to_fp16(a.queue(), w.ssm_conv1d, w.ssm_conv1d_fp16, n).wait();
            }
            {   // ssm_norm [v_head_dim] → cast fp16
                const auto* ti = TT("ssm_norm.weight");
                if (auto m = F32("ssm_norm.weight", w.ssm_norm); !m.empty()) return "layer " + std::to_string(L) + " " + m;
                const uint64_t n = ti->nbytes / sizeof(float);
                w.ssm_norm_fp16 = static_cast<sycl::half*>(a.malloc(n * sizeof(sycl::half)));
                if (!w.ssm_norm_fp16) return layer_err("ssm_norm fp16 malloc");
                own.push_back(w.ssm_norm_fp16); dev_bytes_[dev] += n * sizeof(sycl::half);
                cast_fp32_to_fp16(a.queue(), w.ssm_norm, w.ssm_norm_fp16, n).wait();
            }
            w.ssm_out = LW("ssm_out.weight");   if (!err.empty()) return layer_err("ssm_out");
        } else {
            w.attn_q      = LW("attn_q.weight");      if (!err.empty()) return layer_err("attn_q");
            w.attn_k      = LW("attn_k.weight");      if (!err.empty()) return layer_err("attn_k");
            w.attn_v      = LW("attn_v.weight");      if (!err.empty()) return layer_err("attn_v");
            w.attn_output = LW("attn_output.weight"); if (!err.empty()) return layer_err("attn_output");
            if (auto m = F32("attn_q_norm.weight", w.attn_q_norm); !m.empty()) return "layer " + std::to_string(L) + " " + m;
            if (auto m = F32("attn_k_norm.weight", w.attn_k_norm); !m.empty()) return "layer " + std::to_string(L) + " " + m;
        }

        w.ffn_gate = LW("ffn_gate.weight"); if (!err.empty()) return layer_err("ffn_gate");
        w.ffn_up   = LW("ffn_up.weight");   if (!err.empty()) return layer_err("ffn_up");
        w.ffn_down = LW("ffn_down.weight"); if (!err.empty()) return layer_err("ffn_down");
    }

    // Per-card hybrid caches: count each card's linear/full-attn layers, assign
    // card-local indices, init one DeltaNetState + one KvCache per card.
    std::vector<uint32_t> n_lin(n_dev_, 0), n_full(n_dev_, 0);
    for (uint32_t L = 0; L < n_layers; ++L)
        for (uint32_t tpc = 0; tpc < (tp_ ? 2u : 1u); ++tpc) {   // (tensor parallel: both cards hold every layer, same local index)
            const uint32_t dev = tp_ ? tpc : plan.dev_of_layer[L];
            if (layers_[L].is_linear) dn_local_[L] = n_lin[dev]++;
            else                      kv_local_[L] = n_full[dev]++;
        }
    const Qwen35Config& W = wcfg();   // one card's head counts (tensor parallel: half)
    dn_.resize(n_dev_); kv_.resize(n_dev_);
    cur_.assign(n_dev_, 0);   // P4 B18: every card acts on lane 0 (the live state) until select_lane
    max_ctx_ = max_ctx;
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (n_lin[dev]) {
            DeltaNetStateConfig dc{};
            dc.n_layers_linear = n_lin[dev];
            dc.n_v_heads       = W.ssm_n_v_heads;         // 48 (tensor parallel: 24)
            dc.v_head_dim      = W.ssm_state;             // 128
            dc.k_head_dim      = W.ssm_state;             // 128
            dc.conv_channels   = W.ssm_inner + 2u * W.ssm_n_k_heads * W.ssm_state;  // 10240 (tensor parallel: 5120)
            dc.conv_kernel     = cfg.ssm_conv_kernel;     // 4
            if (auto m = dn_[dev].init(fleet.dev(dev), dc); !m.empty())
                return "dn cache dev " + std::to_string(dev) + ": " + m;
        }
        if (n_full[dev]) {
            KvCacheConfig kc{};
            kc.n_layers_full = n_full[dev];
            kc.n_kv_heads    = W.dense.n_kv_heads;        // 4 (tensor parallel: 2)
            kc.max_ctx       = max_ctx;
            kc.head_dim      = d.head_dim;                // 256
            kc.use_int8      = int8_kv;                   // --int8-kv: halve KV (int8 shadow + fp16 scales)
            if (auto m = kv_[dev].init(fleet.dev(dev), kc); !m.empty())
                return "kv cache dev " + std::to_string(dev) + ": " + m;
        }
    }

    // Phase-2 per-card scratch (allocated once; T-independent). act_q8 = the int-dot
    // decode activation (block_q8_1x [Kmax/32]); prefill_bt grows lazily in sgemv to
    // the largest weight. Kmax = max projection input dim across the model.
    const uint32_t Kmax = std::max(std::max(d.hidden, d.ffn),
                                   std::max(cfg.ssm_inner, d.n_q_heads * d.head_dim));
    act_q8_.assign(n_dev_, nullptr);
    prefill_bt_.assign(n_dev_, nullptr);
    prefill_bt_cap_.assign(n_dev_, 0);
    prefill_dt_.assign(n_dev_, nullptr);
    prefill_dt_cap_.assign(n_dev_, 0);
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        // ×16 rows: row 0 = T=1 decode; rows 0..T-1 = spec-verify batched GEMV (T≤16).
        void* p = fleet.dev(dev).malloc((uint64_t(Kmax) / 32) * sizeof(block_q8_1x) * 16u);
        if (!p) return "act_q8 alloc dev " + std::to_string(dev);
        owned_[dev].push_back(p);
        act_q8_[dev] = p;
    }
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        std::fprintf(stderr, "[qwen35split] card %u weights: %.2f GB\n",
                     dev, double(dev_bytes_[dev]) / 1e9);
    return {};
}

void Qwen35SplitModel::free_ws(uint32_t dev) {
    if (!fleet_ || dev >= ws_.size()) return;
    Workspace& w = ws_[dev];
    auto& alloc = fleet_->dev(dev);
    for (void* p : {static_cast<void*>(w.x), static_cast<void*>(w.x_normed),
                    static_cast<void*>(w.attn_block), static_cast<void*>(w.positions),
                    static_cast<void*>(w.positions3),
                    static_cast<void*>(w.ids), static_cast<void*>(w.logits),
                    static_cast<void*>(w.qg), static_cast<void*>(w.q),
                    static_cast<void*>(w.gate), static_cast<void*>(w.k),
                    static_cast<void*>(w.v), static_cast<void*>(w.attn_out),
                    static_cast<void*>(w.attn_partials),
                    static_cast<void*>(w.ag.qh), static_cast<void*>(w.ag.s), static_cast<void*>(w.ag.p),
                    static_cast<void*>(w.ag.o), static_cast<void*>(w.ag.l),
                    static_cast<void*>(w.dn_qkv), static_cast<void*>(w.dn_conv),
                    static_cast<void*>(w.dn_z), static_cast<void*>(w.dn_qpre),
                    static_cast<void*>(w.dn_kpre), static_cast<void*>(w.dn_vpre),
                    static_cast<void*>(w.dn_g), static_cast<void*>(w.dn_beta),
                    static_cast<void*>(w.dn_out), static_cast<void*>(w.dn_qrep),
                    static_cast<void*>(w.dn_krep), static_cast<void*>(w.dn_alpha_h),
                    static_cast<void*>(w.dn_beta_h), static_cast<void*>(w.dn_alpha64),
                    static_cast<void*>(w.dn_beta64),
                    static_cast<void*>(w.ffn_gate), static_cast<void*>(w.ffn_up),
                    static_cast<void*>(w.ffn_h), static_cast<void*>(w.tp_rx[0]), static_cast<void*>(w.tp_rx[1])})
        if (p) alloc.free(p);
    for (sycl::half* p : w.tp_host) if (p) sycl::free(p, alloc.queue().get_context());
    w = Workspace{};
}

std::string Qwen35SplitModel::ensure_ws(uint32_t dev, uint32_t max_T) {
    Workspace& w = ws_[dev];
    max_T = (max_T + kAttnGemmRowStep - 1) / kAttnGemmRowStep * kAttnGemmRowStep;   // P4 B48: whole row steps
    if (max_T <= w.T) return {};
    if (w.T != 0) free_ws(dev);
    auto& alloc = fleet_->dev(dev);
    auto ah = [&](size_t n) { return static_cast<sycl::half*>(alloc.malloc(n * sizeof(sycl::half))); };
    auto af = [&](size_t n) { return static_cast<float*>(alloc.malloc(n * sizeof(float))); };

    const Qwen35Config& C = wcfg();   // one card's dimensions
    const DenseConfig& d = C.dense;
    const uint64_t T   = max_T;
    const uint32_t H   = d.hidden;                          // 5120
    const uint32_t N_q = d.n_q_heads * d.head_dim;          // 6144
    const uint32_t N_qg = N_q * 2u;                         // 12288
    const uint32_t N_kv = d.n_kv_heads * d.head_dim;        // 1024
    const uint32_t F   = d.ffn;                             // 17408
    const uint32_t SI  = C.ssm_inner;                    // 6144
    const uint32_t cvc = SI + 2u * C.ssm_n_k_heads * C.ssm_state;  // 10240
    const uint32_t Vd  = C.ssm_n_v_heads * C.ssm_state;            // 6144
    const uint32_t Nv  = C.ssm_n_v_heads;               // 48
    const uint32_t Nvp = ((Nv + 63u) / 64u) * 64u;         // 64

    w.x          = ah(T * H);
    w.x_normed   = ah(T * H);
    w.attn_block = ah(T * H);
    w.positions  = static_cast<int32_t*>(alloc.malloc(T * sizeof(int32_t)));
    w.positions3 = static_cast<int32_t*>(alloc.malloc(3 * T * sizeof(int32_t)));   // P4 B45 (12 bytes a row)
    // persistent per-forward buffers (were malloc/free'd EVERY token in forward):
    if (dev == plan_.embed_dev)
        w.ids    = static_cast<int32_t*>(alloc.malloc(T * sizeof(int32_t)));
    if (dev == plan_.head_dev)
        w.logits = ah(cfg_.dense.vocab);
    w.qg         = ah(T * N_qg);
    w.q          = ah(T * N_q);
    w.gate       = ah(T * N_q);
    w.k          = ah(T * N_kv);
    w.v          = ah(T * N_kv);
    w.attn_out   = ah(T * N_q);
    w.dn_qkv     = ah(T * cvc);
    w.dn_conv    = ah(T * cvc);
    w.dn_z       = ah(T * SI);
    w.dn_qpre    = af(T * Vd);
    w.dn_kpre    = af(T * Vd);
    w.dn_vpre    = af(T * Vd);
    w.dn_g       = af(T * Nv);
    w.dn_beta    = af(T * Nv);
    w.dn_out     = af(T * Vd);
    w.dn_qrep    = af(T * Vd);
    w.dn_krep    = af(T * Vd);
    w.dn_alpha_h = ah(T * Nv);
    w.dn_beta_h  = ah(T * Nv);
    w.dn_alpha64 = ah(T * Nvp);
    w.dn_beta64  = ah(T * Nvp);
    w.ffn_gate   = ah(T * F);
    w.ffn_up     = ah(T * F);
    w.ffn_h      = ah(T * F);
    if (tp_) {
        w.tp_rx[0] = ah(T * H);
        w.tp_rx[1] = ah(T * H);
        if (!w.tp_rx[0] || !w.tp_rx[1]) return "qwen35split tensor-parallel receive buffers alloc failed on dev " + std::to_string(dev);
        // (optional: without them the sums take the peer copy)
        for (auto& p : w.tp_host) p = sycl::malloc_host<sycl::half>(uint64_t(T) * H, alloc.queue().get_context());
    }

    if (!w.x || !w.x_normed || !w.attn_block || !w.positions || !w.positions3 || !w.qg || !w.q ||
        !w.gate || !w.k || !w.v || !w.attn_out || !w.dn_qkv || !w.dn_conv ||
        !w.dn_z || !w.dn_qpre || !w.dn_kpre || !w.dn_vpre || !w.dn_g || !w.dn_beta ||
        !w.dn_out || !w.dn_qrep || !w.dn_krep || !w.dn_alpha_h || !w.dn_beta_h ||
        !w.dn_alpha64 || !w.dn_beta64 || !w.ffn_gate || !w.ffn_up || !w.ffn_h)
        return "qwen35split workspace alloc failed on dev " + std::to_string(dev);

    // FA-2 decode partials for cards holding ≥1 full-attn layer (have a KV cache).
    if (kv_[dev].ready()) {
        const uint32_t max_ctx = kv_[dev].config().max_ctx;
        constexpr uint32_t Bc_floor = 64;
        const uint32_t n_chunks_max = (max_ctx + Bc_floor - 1) / Bc_floor;
        const uint64_t n_floats = uint64_t(n_chunks_max) * d.n_q_heads * (d.head_dim + 2);
        w.attn_partials = static_cast<float*>(alloc.malloc(n_floats * sizeof(float)));
        if (!w.attn_partials)
            return "qwen35split attn_partials alloc failed on dev " + std::to_string(dev);
        w.partials_ctx = max_ctx;
        // P4 B48: full_attention_prefill_gemm's scratch. Scores + weights: 32M elements (128 + 64 MB), or 16 rows at
        // this card's largest context when that is more.
        if (attn_gemm_on()) {
            const uint32_t gqa = d.n_q_heads / d.n_kv_heads;
            w.ag.sp_elems = std::max<uint64_t>(uint64_t(32) << 20, uint64_t(16) * max_ctx);
            w.ag.qh = ah(T * N_q);
            w.ag.s  = af(w.ag.sp_elems);
            w.ag.p  = ah(w.ag.sp_elems);
            w.ag.o  = af(T * gqa * d.head_dim);
            w.ag.l  = af(T * gqa);
            if (!w.ag.qh || !w.ag.s || !w.ag.p || !w.ag.o || !w.ag.l)
                return "qwen35split attention scratch alloc failed on dev " + std::to_string(dev);
        }
    }
    w.T = max_T;
    return {};
}

// P4 B48: a prefill chunk's full attention through full_attention_prefill_gemm (two oneDNN matmuls and a softmax)
// from kAttnGemmMinT rows. On by default (gated 2026-10-04: ~/ds41_work/p60/b48/BUILD.md); IE_QWEN35_ATTN_GEMM=0 = the
// streaming kernels.
// P4 B48: Q8_0 weights read in place by the prefill matmul (gemm_nt_s8_f16_onednn). On by default (gated 2026-10-04);
// IE_QWEN35_S8_PREFILL=0 = the expand-to-fp16 route.
uint32_t Qwen35SplitModel::rows_s8_min() {
    static const uint32_t v = [] { const char* e = std::getenv("IE_QWEN35_ROWS_S8_MIN"); return e ? uint32_t(std::max(0, std::atoi(e))) : 6u; }();
    return v;
}
bool Qwen35SplitModel::rows_all_q8() const {
    if (!rows_s8_min() || !s8_prefill_on()) return false;
    auto ok = [](const LayerW& w) {
        if (!(w.ffn_gate.q8_qs && w.ffn_up.q8_qs && w.ffn_down.q8_qs)) return false;
        return w.is_linear ? (w.attn_qkv.q8_qs && w.attn_gate.q8_qs && w.ssm_out.q8_qs)
                           : (w.attn_q.q8_qs && w.attn_k.q8_qs && w.attn_v.q8_qs && w.attn_output.q8_qs);
    };
    for (const auto& w : layers_) if (!ok(w)) return false;
    for (const auto& w : layers1_) if (!ok(w)) return false;
    return output_.q8_qs != nullptr && !layers_.empty();
}

// T rows of a Q8_0 weight on the matrix engine, exactly T rows written (sgemv's in-place matmul without the row padding)
bool Qwen35SplitModel::s8_rows(uint32_t dev, const sycl::half* A, const SplitW& w, sycl::half* out, uint32_t K, uint32_t N, uint32_t T,
                               sycl::event& e) {
    if (!w.q8_qs || !s8_prefill_on() || K % 32u) return false;
    auto& alloc = fleet_->dev(dev);
    auto& q = alloc.queue();
    const uint64_t nd = uint64_t(N) * (K / 32u);
    if (nd > prefill_dt_cap_[dev]) {
        q.wait();   // a queued matmul may still read the old plane
        if (prefill_dt_[dev]) alloc.free(prefill_dt_[dev]);
        prefill_dt_[dev] = static_cast<sycl::half*>(alloc.malloc(nd * sizeof(sycl::half)));
        prefill_dt_cap_[dev] = prefill_dt_[dev] ? nd : 0;
    }
    if (!prefill_dt_[dev]) return false;
    q8_scales_kb_major(q, w.q8_d, prefill_dt_[dev], N, K / 32u);
    return gemm_nt_s8_f16_onednn(q, A, w.q8_qs, prefill_dt_[dev], out, T, N, K, 32, &e);
}

bool Qwen35SplitModel::s8_prefill_on() {
    static const bool on = [] {
        const char* e = std::getenv("IE_QWEN35_S8_PREFILL");
        return !(e && *e && std::atoi(e) == 0) && onednn_available();
    }();
    return on;
}

// P4 B48: a prefill chunk's DeltaNet recurrence through deltanet_scan_prefill (no per-step barriers), from
// kAttnGemmMinT rows at the 128 / 128 head dims. On by default (gated 2026-10-04); IE_QWEN35_DN_SCAN=0 =
// deltanet_recurrence.
bool Qwen35SplitModel::dn_scan_on() {
    static const bool on = [] {
        const char* e = std::getenv("IE_QWEN35_DN_SCAN");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}

// P4 B48: the spec verify's rows through full_attention_fa2_decode_rows -- one launch per pass for the V rows instead of
// V serial single-row calls per layer (the rows kernels run the single-row kernels' code per row: the same bytes).
// On by default (gated 2026-10-04: text equal to plain decode); IE_QWEN35_SPEC_ROWS=0 = the per-row loop.
bool Qwen35SplitModel::spec_rows_on() {
    static const bool on = [] {
        const char* e = std::getenv("IE_QWEN35_SPEC_ROWS");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}

bool Qwen35SplitModel::attn_gemm_on() {
    static const bool on = [] {
        const char* e = std::getenv("IE_QWEN35_ATTN_GEMM");
        return !(e && *e && std::atoi(e) == 0) && onednn_available();
    }();
    return on;
}

// Q8_0-SoA aware GEMV. Decode (T==1): quantize activation → int-dot W8A8 over the
// packed int8 weight (≈½ the F16 bandwidth → decode win). Prefill (T>1): dequant
// the SoA weight → fp16 scratch (grown to the largest weight, reused) → gemm_fp16.
// Non-Q8_0 weights (Q4_K/Q6_K packed, Q5_K/F16) → the existing dense path.
sycl::event Qwen35SplitModel::sgemv(uint32_t dev, const sycl::half* A, const SplitW& w,
                                    sycl::half* out, uint32_t K, uint32_t N, uint32_t T, bool act_ready,
                                    sycl::half* tail16_padding) {
    auto& alloc = fleet_->dev(dev);
    auto& q = alloc.queue();
    const bool verify_rows = spec_verify_gemv_ || t_lane_verify;
    if (w.kq_lo && (T == 1 || (verify_rows && T <= 16)))   // P4 B21: Q6_K/Q5_K/Q4_K decode + verify rows (c32)
        return kq_gemv(dev, A, w, out, K, N, T, act_ready && T == 1);
    if (!w.int_dot())                               // non-SoA fallback
        return dense::gemv_q_T(q, A, w.fp, out, K, N, T);
    if (T == 1) {                                   // decode: int-dot W8A8
        if (!act_ready) DPE(dev, kQuant, quantize_q8_1(q, A, act_q8_[dev], K));
        // SLM-staged activation is the DEFAULT and the faster path: the 32 columns
        // per WG share ONE staged copy of the (reused) activation. The no-SLM `_g`
        // variant (IE_QWEN35_SOA_GMEM=1) was A/B-tested SLOWER (~10×) — each column
        // re-reads the activation from L2, and that traffic outweighs the occupancy
        // gain. Kept opt-in only so the negative result isn't re-discovered.
        static const bool soa_gmem = std::getenv("IE_QWEN35_SOA_GMEM") != nullptr;
        if (soa_gmem)
            return gemv_q8_0_soa_q8_g_sel(q, act_q8_[dev], w.q8_qs, w.q8_d, out, K, N);
        // v2 = coalesced-load lane remap (one 64 B line/SG, no SLM). A/B 2026-08-15
        // (Qwen3.8-27B Q8_0, 2×B70): REGRESSION 12.86 vs 15.96 tg (-19%), PPL held.
        // v1 already runs ~71% of peak BW — the 1-dp4a/iteration loop overhead
        // outweighs the coalescing win. Kept opt-in so the negative result isn't
        // re-discovered (same lesson as the _g variant above).
        static const bool q8_v2 = []{
            const char* e = std::getenv("IE_QWEN35_Q8_SOA_V2");
            return e && std::atoi(e) != 0;
        }();
        if (q8_v2)
            return gemv_q8_0_soa_q8_v2(q, act_q8_[dev], w.q8_qs, w.q8_d, out, K, N);
        sycl::event e = gemv_q8_0_soa_q8_sel(q, act_q8_[dev], w.q8_qs, w.q8_d, out, K, N);
        if (g_dp27.active()) g_dp27.tag(dev, e, DecodeProf::kGemv);
        return e;
    }
    // Spec-decode VERIFY (2 ≤ T ≤ 16, only while spec_verify_gemv_ or this thread's t_lane_verify is set): batched
    // int-dot — every weight block read ONCE and dotted against all T rows. The
    // dequant→gemm path below would re-materialize the whole weight per verify round
    // (~28.5 GB), destroying the amortization spec exists to buy.
    if (verify_rows && w.q8_qs && T >= 2 && T <= 16) {
        if (t_rounds_s8 && rows_s8_min() && T >= rows_s8_min()) { sycl::event e8; if (s8_rows(dev, A, w, out, K, N, T, e8)) return e8; }
        quantize_q8_1(q, A, act_q8_[dev], uint32_t(uint64_t(T) * K));
        if (t_rounds_s8) return rows_q8_product(dev, w, out, K, N, T);
        return gemv_q8_0_soa_q8_batched_sel(q, act_q8_[dev], w.q8_qs, w.q8_d, out, K, N, T);
    }
    // P4 B48: a Q8_0 weight goes to the matmul in place (oneDNN weights decompression): no expand pass. The scale plane
    // is transposed per call (1/16 of the weight's bytes) into a scratch grown to the largest plane.
    if (w.q8_qs && s8_prefill_on()) {
        const uint64_t nd = uint64_t(N) * (K / 32u);
        if (nd > prefill_dt_cap_[dev]) {
            q.wait();   // a queued matmul may still read the old plane
            if (prefill_dt_[dev]) alloc.free(prefill_dt_[dev]);
            prefill_dt_[dev] = static_cast<sycl::half*>(alloc.malloc(nd * sizeof(sycl::half)));
            prefill_dt_cap_[dev] = prefill_dt_[dev] ? nd : 0;
        }
        if (prefill_dt_[dev]) {
            q8_scales_kb_major(q, w.q8_d, prefill_dt_[dev], N, K / 32u);
            g_pf27.mark(dev, q, PfProf27::kExpand);
            sycl::event e;
            const bool padded = sgemv_pad_[dev & 3u];
            const bool m16 = tail16_padding && padded && !verify_rows && T >= 2 && T <= 16 && ws_[dev].T >= 64;
            const uint32_t M = m16 ? 16u : padded ? std::min<uint32_t>((T + kAttnGemmRowStep - 1) / kAttnGemmRowStep * kAttnGemmRowStep,
                                                                         ws_[dev].T) : T;
            // Workspace capacity alone doesn't initialize rows. In particular dn_qkv is reused
            // with two different row strides. Clear after its last producer on this in-order queue.
            if (m16 && M > T) q.memset(tail16_padding, 0, uint64_t(M - T) * K * sizeof(sycl::half));
            if (gemm_nt_s8_f16_onednn(q, A, w.q8_qs, prefill_dt_[dev], out, M, N, K, 32, &e)) {
                if (m16) {
                    static std::once_flag sent[2];   // first successful submission on each TP card
                    std::call_once(sent[dev], [&] {
                        std::fprintf(stderr, "[q27-tail-projection] card=%u T=%u M=16 K=%u N=%u oneDNN-jit submitted\n", dev, T, K, N);
                    });
                }
                g_pf27.mark(dev, q, PfProf27::kGemm);
                return e;
            }
            static std::once_flag said;
            std::call_once(said, [&] {
                std::fprintf(stderr, "[qwen35split] IE_QWEN35_S8_PREFILL: no jitted oneDNN kernel (%s); the expand route\n",
                             onednn_nt_s8_f16_impl(q, M, N, K, 32).c_str());
            });
        }
    }
    // prefill: dequant SoA → fp16 scratch, then the batched gemm via gemv_q_T(F16).
    const uint64_t need = uint64_t(K) * N;
    if (need > prefill_bt_cap_[dev]) {
        if (prefill_bt_[dev]) { q.wait(); alloc.free(prefill_bt_[dev]); }
        prefill_bt_[dev] = static_cast<sycl::half*>(alloc.malloc(need * sizeof(sycl::half)));
        prefill_bt_cap_[dev] = prefill_bt_[dev] ? need : 0;
    }
    if (!prefill_bt_[dev]) { std::fprintf(stderr, "qwen35split: prefill_bt alloc failed\n"); return {}; }
    if (w.kq == DType::kQ6_K)
        dequant_q6k_c32_to_Bt(q, w.kq_lo, static_cast<const uint8_t*>(w.kq_hi), static_cast<const int8_t*>(w.kq_sc),
                              static_cast<const uint16_t*>(w.kq_d), prefill_bt_[dev], K, N);
    else if (w.kq == DType::kQ5_K)
        dequant_q5k_c32_to_Bt(q, w.kq_lo, static_cast<const uint32_t*>(w.kq_hi), static_cast<const uint16_t*>(w.kq_sc),
                              static_cast<const uint32_t*>(w.kq_d), prefill_bt_[dev], K, N);
    else if (w.kq == DType::kQ4_K)
        dequant_q4k_c32_to_Bt(q, w.kq_lo, static_cast<const uint16_t*>(w.kq_sc), static_cast<const uint32_t*>(w.kq_d),
                              prefill_bt_[dev], K, N);
    else
        dequant_q8_0_soa_to_Bt(q, w.q8_qs, w.q8_d, prefill_bt_[dev], K, N);
    g_pf27.mark(dev, q, PfProf27::kExpand);
    sycl::event e = dense::gemv_q_T(q, A, DenseQuantPtr{prefill_bt_[dev], DType::kF16}, out, K, N, T);
    g_pf27.mark(dev, q, PfProf27::kGemm);
    return e;
}

// forward()'s per-card layer walk (2026-10-21: moved out of forward() unchanged but for the state it acts on, so the request
// lanes' MTP rounds run the same verify walk on a lane's state: forward_stage_verify). The header's note.
void Qwen35SplitModel::card_layers(uint32_t dev, uint32_t T, uint32_t start_pos, KvCache& kv, DeltaNetState& dn,
                                   Qwen35SpecCheckpoint* ckp, bool verify, bool mrope, float* vpart, void* vtable,
                                   uint64_t vfloats, const std::function<void(sycl::queue&, int)>* mark) {
    const Qwen35Config& C = wcfg();   // one card's dimensions (tensor parallel: half the heads / FFN)
    const DenseConfig& dc = C.dense;
    const uint32_t H    = dc.hidden;                    // 5120
    const uint32_t HD   = dc.head_dim;                  // 256
    const uint32_t N_q  = dc.n_q_heads  * HD;           // 6144
    const uint32_t N_qg = N_q * 2u;                     // 12288
    const uint32_t N_kv = dc.n_kv_heads * HD;           // 1024
    const uint32_t F    = dc.ffn;                       // 17408
    const uint32_t rope_n = dc.rope_dim;                // 64 (partial)
    const float    eps  = dc.rms_eps;
    const uint32_t n_layers = C.n_transformer_layers();
    const uint32_t n_kv = dc.n_kv_heads;
    Workspace& w = ws_[dev];
    auto& q = fleet_->dev(dev).queue();
    const uint64_t per_layer_kv =
        uint64_t(n_kv) * (kv.ready() ? kv.config().max_ctx : 0u) * HD;
    // P4 B48: the verify rows' attention plan (all rows on this card's cache, row i at start_pos + i with the kernel
    // the per-row loop would give it), built once per walk and run per layer with its KV slot.
    FaDecodeRowsPlan vplan;
    bool vrows = false;
    if (verify && vpart && spec_rows_on() && T >= 2 && T <= kFaDecodeRowsMax && kv.ready() && w.attn_partials) {
        static const bool dec_vec_p = []{
            const char* e = std::getenv("IE_Q35_FA2_VEC");
            return !e || std::atoi(e) != 0;
        }();
        const uint32_t max_ctx = kv.config().max_ctx;
        FaDecodeRow rows[kFaDecodeRowsMax];
        for (uint32_t i = 0; i < T; ++i) {
            rows[i].k_base = kv.k_ptr();
            rows[i].v_base = kv.v_ptr();
            rows[i].layer_stride = per_layer_kv;
            rows[i].start_pos = start_pos + i;
            rows[i].max_ctx = max_ctx;
            rows[i].kind = q35::xmx_decode(start_pos + i, max_ctx) ? FaDecodeKind::kXmx
                         : dec_vec_p ? FaDecodeKind::kVec : FaDecodeKind::kAuto;
        }
        vrows = fa2_decode_rows_plan(q, rows, T, dc.n_q_heads, dc.n_kv_heads, HD, vfloats, vtable, vplan);
    }

    for (uint32_t L = 0; L < n_layers; ++L) {
        if (!on_dev(L, dev)) continue;
        const LayerW& w_l = lay(dev, L);
        // pre-attn norm
        DPE(dev, kNorm, rms_norm_f32w(q, w.x, w_l.attn_norm, w.x_normed, T, H, eps));

        if (w_l.is_linear) {
            // ---- gated-DeltaNet (27B conventions: separate ssm_alpha/beta,
            // tile repeat 16→48). Lifted verbatim from qwen35_dense.cpp. ----
            const uint32_t SKH = C.ssm_n_k_heads;          // 16
            const uint32_t SVH = C.ssm_n_v_heads;          // 48
            const uint32_t SHD = C.ssm_state;              // 128
            const uint32_t SI  = C.ssm_inner;              // 6144
            const uint32_t conv_ch = SI + 2u * SKH * SHD;     // 10240
            const uint32_t kw  = SKH * SHD;                   // 2048
            const uint32_t rep = SVH / SKH;                   // 3 (16→48)
            const float qscale = 1.0f / sycl::sqrt(float(SHD));

            sgemv(dev, w.x_normed, w_l.attn_qkv, w.dn_qkv, H, conv_ch, T);
            sycl::half* conv_state = dn.conv_state_ptr() +
                uint64_t(dn_local_[L]) * dn.conv_elems_per_layer();
            if (ckp) {
                // Fused: ONE snapshot kernel + ONE batched conv, replacing the
                // T×(conv(T=1) + state memcpy) loop. The conv state is raw
                // input halfs shifted through ([kernel-1, ch]; row p after
                // position s = token s-(kernel-2)+p, pre-state for negatives),
                // so all T post-position states are pure index remaps of
                // (pre-state, dn_qkv) — byte-identical to what the per-step
                // memcpys captured. The batched conv itself is byte-identical
                // to T streaming steps (causal), per the original note.
                Qwen35SpecCheckpoint& ck = *ckp;
                const uint64_t ce = dn.conv_elems_per_layer();
                {
                    const uint32_t km1 = C.ssm_conv_kernel - 1;
                    const uint32_t ch  = conv_ch;
                    const sycl::half* xin = w.dn_qkv;
                    const sycl::half* pst = conv_state;
                    sycl::half* ck_base = ck.ckpt_conv + uint64_t(dn_local_[L]) * ce;
                    const uint64_t ck_step = uint64_t(ck.n_lin) * ce;
                    q.submit([&](sycl::handler& h) {
                        h.parallel_for(sycl::range<3>(T, km1, ch), [=](sycl::id<3> id) {
                            const uint32_t s = uint32_t(id[0]);
                            const uint32_t p = uint32_t(id[1]);
                            const uint32_t c = uint32_t(id[2]);
                            const int32_t i = int32_t(s) - int32_t(km1 - 1) + int32_t(p);
                            const sycl::half v = (i >= 0)
                                ? xin[uint64_t(i) * ch + c]
                                : pst[uint64_t(uint32_t(i + int32_t(km1))) * ch + c];
                            ck_base[uint64_t(s) * ck_step + uint64_t(p) * ch + c] = v;
                        });
                    });
                }
                depthwise_conv1d_causal(q, w.dn_qkv, w_l.ssm_conv1d_fp16, conv_state,
                                        w.dn_conv, T, conv_ch, C.ssm_conv_kernel);
            } else {
            DPE(dev, kDnConv, depthwise_conv1d_causal(q, w.dn_qkv, w_l.ssm_conv1d_fp16, conv_state,
                                    w.dn_conv, T, conv_ch, C.ssm_conv_kernel));
            }
            DPE(dev, kDnMisc, cast_qkv_split_fp16_to_fp32(q, w.dn_conv, w.dn_qpre, w.dn_kpre, w.dn_vpre, T, kw, SI));
            DPE(dev, kDnMisc, l2_norm_scale(q, w.dn_qpre, w.dn_qpre, T * SKH, SHD, qscale, 1e-6f));
            DPE(dev, kDnMisc, l2_norm_scale(q, w.dn_kpre, w.dn_kpre, T * SKH, SHD, 1.0f,   1e-6f));
            // TILE repeat 16→48 (interleave=false, the VALIDATED 27B convention)
            DPE(dev, kDnMisc, repeat_interleave_heads(q, w.dn_qpre, w.dn_qrep, T, SKH, SHD, rep));
            DPE(dev, kDnMisc, repeat_interleave_heads(q, w.dn_kpre, w.dn_krep, T, SKH, SHD, rep));
            // separate N-padded ssm_alpha/ssm_beta projections → batched gemm → compact
            const uint32_t SVHp = ((SVH + 63u) / 64u) * 64u;   // 64
            if (((verify && T >= 2 && T <= 16) || T == 1) &&   // P4 B22: T == 1 too (the same leaf, one launch)
                w_l.ssm_alpha.dt == DType::kF16 && w_l.ssm_beta.dt == DType::kF16) {
                // Spec VERIFY: per-row math is REQUIRED (the batched gemm's fp
                // order differs in the last bit and breaks losslessness). The
                // fused kernel runs the T=1 F16 leaf verbatim per (row, mat)
                // in ONE launch instead of 2·T tiny N=64 launches.
                DPE(dev, kGemvSmall, gemv_fp16_rows_dual(q, w.x_normed, H,
                    static_cast<const sycl::half*>(w_l.ssm_alpha.p), w.dn_alpha64,
                    static_cast<const sycl::half*>(w_l.ssm_beta.p),  w.dn_beta64,
                    SVHp, H, SVHp, T));
            } else if (verify && T >= 2 && T <= 16) {
                // Non-F16 alpha/beta (never seen for qwen35; kept as the exact
                // per-row fallback for other dtypes).
                for (uint32_t t = 0; t < T; ++t) {
                    dense::gemv_q_T(q, w.x_normed + uint64_t(t) * H, w_l.ssm_alpha,
                                    w.dn_alpha64 + uint64_t(t) * SVHp, H, SVHp, 1);
                    dense::gemv_q_T(q, w.x_normed + uint64_t(t) * H, w_l.ssm_beta,
                                    w.dn_beta64 + uint64_t(t) * SVHp, H, SVHp, 1);
                }
            } else {
            DPE(dev, kGemvSmall, dense::gemv_q_T(q, w.x_normed, w_l.ssm_alpha, w.dn_alpha64, H, SVHp, T));
            DPE(dev, kGemvSmall, dense::gemv_q_T(q, w.x_normed, w_l.ssm_beta,  w.dn_beta64,  H, SVHp, T));
            }
            DPE(dev, kDnMisc, extract_cols(q, w.dn_alpha64, w.dn_alpha_h, T, SVH, SVHp));
            DPE(dev, kDnMisc, extract_cols(q, w.dn_beta64,  w.dn_beta_h,  T, SVH, SVHp));
            DPE(dev, kDnMisc, compute_g_beta_h16(q, w.dn_alpha_h, w.dn_beta_h, w_l.ssm_a, w_l.ssm_dt_bias,
                               w.dn_g, w.dn_beta, T, SVH));
            float* state_layer = dn.state_ptr() +
                uint64_t(dn_local_[L]) * dn.state_elems_per_layer();
            if (ckp) {
                // Fused scan + per-position snapshot: ONE launch replaces the
                // T×(recurrence(T=1) + D2D state memcpy) loop. Bit-identical:
                // K×(T=1) == 1×(T=K) (sequential scan, fp32 state), and the
                // in-kernel post-step store equals what the memcpy captured.
                Qwen35SpecCheckpoint& ck = *ckp;
                const uint64_t se = dn.state_elems_per_layer();
                deltanet_recurrence_ckpt(q,
                    w.dn_qrep, w.dn_krep, w.dn_vpre, w.dn_g, w.dn_beta,
                    state_layer, w.dn_out,
                    ck.ckpt_state + uint64_t(dn_local_[L]) * se,
                    /*ckpt_step=*/uint64_t(ck.n_lin) * se,
                    T, SVH, SHD, SHD);
            } else {
            if (dn_scan_on() && T >= kAttnGemmMinT && SHD == 128)   // P4 B48
                deltanet_scan_prefill(q, w.dn_qrep, w.dn_krep, w.dn_vpre, w.dn_g, w.dn_beta, state_layer, w.dn_out, T, SVH);
            else
            DPE(dev, kDnRec, deltanet_recurrence(q, w.dn_qrep, w.dn_krep, w.dn_vpre, w.dn_g, w.dn_beta,
                                state_layer, w.dn_out, /*B=*/1, T, SVH, SHD, SHD));
            }
            // gated RMS-norm with z = attn_gate · x_normed (reuse dn_qkv as out)
            if (verify && T >= 2 && T <= 16 && w_l.attn_gate.q8_qs && w_l.attn_qkv.int_dot()) {
                // This walk's int-dot QKV populated act_q8_; a dense fallback did not.
                // Nothing since QKV quantizes an activation (αβ uses the F16 leaf).
                // Call the batched kernel directly, skipping the re-quantize.
                gemv_q8_0_soa_q8_batched_sel(q, act_q8_[dev],
                    w_l.attn_gate.q8_qs, w_l.attn_gate.q8_d, w.dn_z, H, SI, T);
            } else {
                sgemv(dev, w.x_normed, w_l.attn_gate, w.dn_z, H, SI, T);
            }
            DPE(dev, kDnMisc, gated_rms_norm(q, w.dn_out, w.dn_z, w_l.ssm_norm_fp16, w.dn_qkv,
                           T * SVH, SHD, eps));
            sgemv(dev, w.dn_qkv, w_l.ssm_out, w.attn_block, SI, H, T);
        } else {
            // ---- gated full-attention (lifted verbatim from qwen35_dense.cpp) ----
            if (verify && T >= 2 && T <= 16 &&
                w_l.attn_q.q8_qs && w_l.attn_k.q8_qs && w_l.attn_v.q8_qs) {
                // Verify: ONE activation quantize for q/k/v (sgemv would run it
                // 3×) and k+v in a dual launch (same [H, N_kv] shape). Same
                // kernels, same op order → bit-identical.
                quantize_q8_1(q, w.x_normed, act_q8_[dev],
                              uint32_t(uint64_t(T) * H));
                gemv_q8_0_soa_q8_batched_sel(q, act_q8_[dev],
                    w_l.attn_q.q8_qs, w_l.attn_q.q8_d, w.qg, H, N_qg, T);
                split_q_gate_per_head(q, w.qg, w.q, w.gate, T, dc.n_q_heads, HD);
                gemv_q8_0_soa_q8_batched_dual_sel(q, act_q8_[dev],
                    w_l.attn_k.q8_qs, w_l.attn_k.q8_d, w.k,
                    w_l.attn_v.q8_qs, w_l.attn_v.q8_d, w.v, H, N_kv, T);
            } else {
                // P4 B21: at T == 1 k and v reuse q's quantized x_normed when q went through an int-dot route
                const bool qa = T == 1 && w_l.attn_q.int_dot();
                sgemv(dev, w.x_normed, w_l.attn_q, w.qg, H, N_qg, T);
                DPE(dev, kAttnPre, split_q_gate_per_head(q, w.qg, w.q, w.gate, T, dc.n_q_heads, HD));
                sgemv(dev, w.x_normed, w_l.attn_k, w.k, H, N_kv, T, qa);
                sgemv(dev, w.x_normed, w_l.attn_v, w.v, H, N_kv, T, qa && w_l.attn_k.int_dot());
            }
            DPE(dev, kAttnPre, rms_norm_f32w(q, w.q, w_l.attn_q_norm, w.q, T * dc.n_q_heads,  HD, eps));
            DPE(dev, kAttnPre, rms_norm_f32w(q, w.k, w_l.attn_k_norm, w.k, T * dc.n_kv_heads, HD, eps));
            if (mrope) {   // P4 B45 vision: the 3-stream M-RoPE (== rope_partial when the streams are equal)
                rope_imrope3(q, w.q, w.positions3, w.q, T, dc.n_q_heads,  HD, rope_n, dc.rope_theta);
                rope_imrope3(q, w.k, w.positions3, w.k, T, dc.n_kv_heads, HD, rope_n, dc.rope_theta);
            } else {
            DPE(dev, kAttnPre, rope_partial(q, w.q, w.positions, w.q, T, dc.n_q_heads,  HD, rope_n, dc.rope_theta));
            DPE(dev, kAttnPre, rope_partial(q, w.k, w.positions, w.k, T, dc.n_kv_heads, HD, rope_n, dc.rope_theta));
            }
            auto& kvc = kv;
            const uint32_t li = kv_local_[L];   // card-local full-attn layer index
            sycl::half* kc = kvc.k_ptr() + per_layer_kv * li;
            sycl::half* vc = kvc.v_ptr() + per_layer_kv * li;
            const uint32_t max_ctx = kvc.config().max_ctx;
            if (T == 1 && w.attn_partials) {
                // INT8-KV decode (--int8-kv) when the int8 shadow is populated up to
                // start_pos; else fp16 FA2. Mirrors qwen35_dense.cpp / the crown split.
                if (kvc.is_int8() && kvc.k_int8_ptr() && start_pos == kvc.int8_length(li)) {
                    const uint64_t i8pl = uint64_t(dc.n_kv_heads) * max_ctx * HD;
                    const uint64_t scpl = uint64_t(dc.n_kv_heads) * max_ctx;
                    full_attention_fa2_decode_int8(q, w.q, w.k, w.v,
                                                   kvc.k_int8_ptr() + i8pl * li,
                                                   kvc.v_int8_ptr() + i8pl * li,
                                                   kvc.k_scales_ptr() + scpl * li,
                                                   kvc.v_scales_ptr() + scpl * li,
                                                   nullptr, nullptr,
                                                   w.attn_out, w.attn_partials, start_pos,
                                                   dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                    kvc.set_int8_length(li, start_pos + 1);
                } else {
                    // IE_Q35_FA2_VEC: same llama fattn-vec decode port the dense path
                    // runs DEFAULT ON (+47% long-ctx 16K decode, short-ctx neutral,
                    // PPL held — 2026-07-18 A/B). Same kernel, same buffers/partials
                    // format, per-card pointers here. IE_Q35_FA2_VEC=0 kills both
                    // paths back to v1.
                    static const bool dec_vec = []{
                        const char* e = std::getenv("IE_Q35_FA2_VEC");
                        return !e || std::atoi(e) != 0;
                    }();
                    // P4 B23: the XMX kernel from IE_Q35_XMX_DECODE_MIN context (default on, IE_Q35_XMX_DECODE=0 off;
                    // numerics change; q35_xmx_decode.hpp).
                    if (q35::xmx_decode(start_pos, max_ctx))
                        DPE(dev, kAttn, full_attention_fa2_decode_xmx(q, w.q, w.k, w.v, kc, vc, w.attn_out,
                                                      w.attn_partials, start_pos,
                                                      dc.n_q_heads, dc.n_kv_heads, HD, max_ctx));
                    else if (dec_vec)
                        DPE(dev, kAttn, full_attention_fa2_decode_vec(q, w.q, w.k, w.v, kc, vc, w.attn_out,
                                                      w.attn_partials, start_pos,
                                                      dc.n_q_heads, dc.n_kv_heads, HD, max_ctx));
                    else
                        DPE(dev, kAttn, full_attention_fa2_decode(q, w.q, w.k, w.v, kc, vc, w.attn_out,
                                                  w.attn_partials, start_pos,
                                                  dc.n_q_heads, dc.n_kv_heads, HD, max_ctx));
                }
            } else if (verify && T <= 16 && w.attn_partials) {
                // Spec-decode VERIFY: LOOP the decode kernel over the T positions —
                // bit-identical to T sequential T==1 decode steps (the prefill
                // leaves below are NOT; same lesson as qwen35_dense.cpp's verify).
                // Mirror the decode branch's kernel choice exactly (vec default).
                static const bool dec_vec_v = []{
                    const char* e = std::getenv("IE_Q35_FA2_VEC");
                    return !e || std::atoi(e) != 0;
                }();
                if (vrows) {
                    // P4 B48: the T rows share this cache, and a row attends the rows before it: append them all first
                    // (the rows kernels append per kernel kind, and a group that straddles the XMX threshold would run
                    // its later rows before its earlier ones were appended), then one launch per pass. The XMX kind's
                    // append must not zero the group's own rows: the _shared entry point.
                    const sycl::half* k_in = w.k; const sycl::half* v_in = w.v;
                    const uint32_t nkv = dc.n_kv_heads;
                    ie::ps(q, "q27_verify_rows_append", [&](sycl::handler& h) {
                        h.parallel_for(sycl::range<1>(uint64_t(T) * nkv * HD), [=](sycl::id<1> id) {
                            const uint64_t idx = id[0];
                            const uint32_t d   = uint32_t(idx % HD);
                            const uint32_t kvh = uint32_t((idx / HD) % nkv);
                            const uint32_t t   = uint32_t(idx / (uint64_t(nkv) * HD));
                            const uint64_t o   = (uint64_t(kvh) * max_ctx + (start_pos + t)) * HD + d;
                            kc[o] = k_in[idx];
                            vc[o] = v_in[idx];
                        });
                    });
                    full_attention_fa2_decode_rows_shared(q, vplan, w.q, w.k, w.v, w.attn_out, vpart, li,
                                                          start_pos + T);
                } else
                for (uint32_t t = 0; t < T; ++t) {
                    if (q35::xmx_decode(start_pos + t, max_ctx))   // P4 B23: same choice per position as decode
                        full_attention_fa2_decode_xmx(q,
                            w.q + uint64_t(t) * N_q, w.k + uint64_t(t) * N_kv,
                            w.v + uint64_t(t) * N_kv, kc, vc,
                            w.attn_out + uint64_t(t) * N_q, w.attn_partials,
                            start_pos + t, dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                    else if (dec_vec_v)
                        full_attention_fa2_decode_vec(q,
                            w.q + uint64_t(t) * N_q, w.k + uint64_t(t) * N_kv,
                            w.v + uint64_t(t) * N_kv, kc, vc,
                            w.attn_out + uint64_t(t) * N_q, w.attn_partials,
                            start_pos + t, dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                    else
                        full_attention_fa2_decode(q,
                            w.q + uint64_t(t) * N_q, w.k + uint64_t(t) * N_kv,
                            w.v + uint64_t(t) * N_kv, kc, vc,
                            w.attn_out + uint64_t(t) * N_q, w.attn_partials,
                            start_pos + t, dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                }
                if (kvc.is_int8()) kvc.quantize_to_int8(q, li, start_pos, T);
            } else {
                // Long-ctx full-attn prefill: route the hd256 layers through the Gemma
                // wide-tile kernel at ctx >= minctx — same gate as qwen35_dense.cpp
                // (argmax-bit-identical at hd256; naive O(T²) re-reads the whole KV T×
                // and collapsed 16K prefill 4.35× on the dense path before this).
                // Opt-out IE_QWEN35_NO_FA2_TILE; tune IE_QWEN35_FA2_TILE_MINCTX.
                static const bool no_tile = std::getenv("IE_QWEN35_NO_FA2_TILE") != nullptr;
                static const uint32_t tile_minctx = []() -> uint32_t {
                    const char* e = std::getenv("IE_QWEN35_FA2_TILE_MINCTX");
                    if (!e) return 6144u;
                    int v = std::atoi(e); return v > 0 ? uint32_t(v) : 6144u;
                }();
                if (w.ag.s && T >= kAttnGemmMinT) {   // P4 B48
                    full_attention_prefill_gemm(q, w.q, w.k, w.v, kc, vc, w.attn_out, T, start_pos,
                                                dc.n_q_heads, dc.n_kv_heads, HD, max_ctx, w.ag);
                } else if (!no_tile && HD == 256 && (start_pos + T) >= tile_minctx) {
                    full_attention_fa2_prefill_tile_gemma(
                        q, w.q, w.k, w.v, kc, vc, w.attn_out, T, start_pos,
                        dc.n_q_heads, dc.n_kv_heads, HD, max_ctx,
                        0 /*window: full causal*/);
                } else {
                    full_attention(q, w.q, w.k, w.v, kc, vc, w.attn_out, T, start_pos,
                                   dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                }
                // Post-quantize the fp16 prefill rows into the int8 shadow so the next
                // T=1 decode step can take the int8 path.
                if (kvc.is_int8()) kvc.quantize_to_int8(q, li, start_pos, T);
            }
            kvc.set_length(li, start_pos + T);
            DPE(dev, kAttnPre, sigmoid_gate(q, w.attn_out, w.gate, w.attn_out, uint64_t(T) * N_q));
            sgemv(dev, w.attn_out, w_l.attn_output, w.attn_block, N_q, H, T);
        }
        if (mark) (*mark)(q, w_l.is_linear ? 0 : 1);   // pre-norm + DeltaNet/attn block

        // residual + pre-FFN (post-attention) norm (27B fused order) → dense SwiGLU
        tp_ar(dev, w.attn_block, uint64_t(T) * H);   // tensor parallel: the block's two halves summed on both cards
        DPE(dev, kNorm, residual_add_rms_norm_fused(q, w.x, w.attn_block, w_l.post_attn_norm,
                                    w.x_normed, T, H, eps));
        if (verify && T >= 2 && T <= 16 &&
            w_l.ffn_gate.q8_qs && w_l.ffn_up.q8_qs) {
            // Verify: gate+up in ONE dual launch off ONE activation quantize
            // (sgemv would quantize the same T×H rows twice and serialize
            // the two big GEMVs on the in-order queue). Bit-identical.
            quantize_q8_1(q, w.x_normed, act_q8_[dev],
                          uint32_t(uint64_t(T) * H));
            gemv_q8_0_soa_q8_batched_dual_sel(q, act_q8_[dev],
                w_l.ffn_gate.q8_qs, w_l.ffn_gate.q8_d, w.ffn_gate,
                w_l.ffn_up.q8_qs,   w_l.ffn_up.q8_d,   w.ffn_up,
                H, F, T);
        } else {
            sgemv(dev, w.x_normed, w_l.ffn_gate, w.ffn_gate, H, F, T);
            sgemv(dev, w.x_normed, w_l.ffn_up,   w.ffn_up,   H, F, T, T == 1 && w_l.ffn_gate.int_dot());   // P4 B21
        }
        DPE(dev, kElem, swiglu(q, w.ffn_gate, w.ffn_up, w.ffn_h, uint64_t(T) * F));
        sgemv(dev, w.ffn_h, w_l.ffn_down, w.attn_block, F, H, T);
        tp_ar(dev, w.attn_block, uint64_t(T) * H);   // tensor parallel: the FFN's two halves
        DPE(dev, kElem, residual_add(q, w.x, w.attn_block, w.x, uint64_t(T) * H));
        if (mark) (*mark)(q, 2);   // post-norm + dense SwiGLU FFN
    }
}

std::string Qwen35SplitModel::forward(const int32_t* input_ids, uint32_t T,
                                      uint32_t start_pos, bool reset_kv,
                                      sycl::half* out_logits_host,
                                      sycl::half* all_logits_dev,
                                      sycl::half* hidden_pre_norm_dev,
                                      std::vector<Qwen35SpecCheckpoint>* ckpts) {
    if (T == 0) return "T == 0";
    // Checkpoint mode: per-card per-position DeltaNet snapshots (spec verify).
    const bool ckpt_mode = ckpts && ckpts->size() == n_dev_ && T >= 1 &&
                           !ckpts->empty() && (*ckpts)[0].K >= T;
    const DenseConfig& dc = cfg_.dense;
    const uint32_t H    = dc.hidden;                    // 5120
    const uint32_t HD   = dc.head_dim;                  // 256
    const uint32_t V    = dc.vocab;
    const float    eps  = dc.rms_eps;

    // env-gated decode phase profiler (IE_QWEN35_PROFILE=1). Wait-bracketed →
    // absolute total runs slower than prod; read it as a RELATIVE breakdown.
    static const bool prof = std::getenv("IE_QWEN35_PROFILE") != nullptr;
    using pclk = std::chrono::steady_clock;
    static double pf_dn = 0, pf_attn = 0, pf_ffn = 0, pf_head = 0, pf_other = 0, pf_total = 0;
    static uint64_t pf_tok = 0, pf_calls = 0;
    auto pms = [](pclk::time_point a, pclk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    pclk::time_point pf_t0 = pclk::now();
    pclk::time_point pf_last;
    auto mark = [&](sycl::queue& qq, double& acc) {
        if (!prof) return;
        qq.wait();
        auto now = pclk::now();
        acc += pms(pf_last, now);
        pf_last = now;
    };
    const std::function<void(sycl::queue&, int)> mark_kind = [&](sycl::queue& qq, int k) {
        mark(qq, k == 0 ? pf_dn : k == 1 ? pf_attn : pf_ffn);
    };

    if (ws_.size() != n_dev_) ws_.assign(n_dev_, {});
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (auto m = ensure_ws(dev, T); !m.empty()) return m;
    g_dp27.begin(T, start_pos);

    // positions on every card (+ the [3, T] M-RoPE streams while vision is staged, P4 B45); reset per-card hybrid
    // state on a fresh sequence.
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (ws_[dev].positions) upload_positions(dev, start_pos, T, vis_);
        if (reset_kv) {
            if (dn_[dev].ready()) dn_[dev].reset(fleet_->dev(dev).queue());
            if (kv_[dev].ready()) kv_[dev].reset();
        }
    }

    // embedding → ws_[embed_dev].x
    {
        auto& q = fleet_->dev(plan_.embed_dev).queue();
        int32_t* d_ids = ws_[plan_.embed_dev].ids;   // persistent [T] (ensure_ws)
        if (!d_ids) return "d_ids alloc failed";
        fleet_->dev(plan_.embed_dev).h2d(d_ids, input_ids, T * sizeof(int32_t));
        if (token_embd_dtype_ == DType::kQ4_K)
            embedding_lookup_q4k(q, d_ids, token_embd_, ws_[plan_.embed_dev].x, T, H);
        else if (token_embd_dtype_ == DType::kQ8_0)
            embedding_lookup_q8_0(q, d_ids, token_embd_, ws_[plan_.embed_dev].x, T, H);
        else if (token_embd_dtype_ == DType::kQ5_K)
            embedding_lookup_q5k(q, d_ids, token_embd_, ws_[plan_.embed_dev].x, T, H);
        else
            embedding_lookup_q6k(q, d_ids, token_embd_, ws_[plan_.embed_dev].x, T, H);
        splice_vision(ws_[plan_.embed_dev].x, start_pos, T, vis_);   // P4 B45: the image rows (in-order: after the gather)
        q.wait();
        g_dp27.phase(DecodeProf::kSetup);
    }

    // device-by-device: copy residual in from prior card, run this card's layers.
    for (bool& b : sgemv_pad_) b = true;   // P4 B48: the layer loops' operands are workspace buffers (cleared before the head)
    // P4 B48: the verify rows' partials / table, allocated at the first verify (in owned_)
    auto vrows_alloc = [&](uint32_t dev) {
        Workspace& w = ws_[dev];
        if (spec_verify_gemv_ && spec_rows_on() && T >= 2 && T <= kFaDecodeRowsMax && kv_[dev].ready() && w.attn_partials) {
            if (vrows_partials_.size() != n_dev_) { vrows_partials_.assign(n_dev_, nullptr); vrows_table_.assign(n_dev_, nullptr); }
            const uint32_t max_ctx = kv_[dev].config().max_ctx;
            if (!vrows_partials_[dev]) {
                vrows_partials_floats_ = fa2_decode_rows_partials_floats(dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                void* pp = fleet_->dev(dev).malloc(uint64_t(kFaDecodeRowsMax) * vrows_partials_floats_ * sizeof(float));
                void* tt = fleet_->dev(dev).malloc(kFaDecodeRowsTableBytes);
                if (pp && tt) {
                    owned_[dev].push_back(pp); owned_[dev].push_back(tt);
                    vrows_partials_[dev] = static_cast<float*>(pp); vrows_table_[dev] = tt;
                } else {
                    if (pp) fleet_->dev(dev).free(pp);
                    if (tt) fleet_->dev(dev).free(tt);
                }
            }
        }
    };
    if (tp_) {   // tensor parallel: card 0's embedding rows to card 1, then both cards' walks at once
        tp_bcast_x(T);
        for (uint32_t dev = 0; dev < n_dev_; ++dev) vrows_alloc(dev);
        const std::function<std::string(uint32_t)> walk = [&](uint32_t dev) -> std::string {
            card_layers(dev, T, start_pos, kv_[dev], dn_[dev], ckpt_mode ? &(*ckpts)[dev] : nullptr, spec_verify_gemv_, vis_.n != 0,
                        vrows_partials_.size() == n_dev_ ? vrows_partials_[dev] : nullptr,
                        vrows_table_.size() == n_dev_ ? vrows_table_[dev] : nullptr, vrows_partials_floats_, nullptr);
            fleet_->dev(dev).queue().wait();
            return {};
        };
        if (auto e = tp_each(walk); !e.empty()) { for (bool& b : sgemv_pad_) b = false; return "tensor parallel: " + e; }
    } else
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        Workspace& w = ws_[dev];
        auto& q = fleet_->dev(dev).queue();
        if (dev > 0) {   // residual hand-off at the card boundary (ONE copy)
            fleet_->copy_across(dev - 1, w.x, dev, ws_[dev - 1].x,
                                uint64_t(T) * H * sizeof(sycl::half));
            g_dp27.phase(DecodeProf::kHand);
        }
        vrows_alloc(dev);
        if (prof) { q.wait(); pf_last = pclk::now(); }
        card_layers(dev, T, start_pos, kv_[dev], dn_[dev], ckpt_mode ? &(*ckpts)[dev] : nullptr, spec_verify_gemv_, vis_.n != 0,
                    vrows_partials_.size() == n_dev_ ? vrows_partials_[dev] : nullptr,
                    vrows_table_.size() == n_dev_ ? vrows_table_[dev] : nullptr, vrows_partials_floats_,
                    prof ? &mark_kind : nullptr);
        q.wait();   // finish this card before the boundary copy reads its ws.x
        g_dp27.phase(dev == 0 ? DecodeProf::kCard0 : DecodeProf::kCard1);
        g_dp27.sync(dev);
    }

    for (bool& b : sgemv_pad_) b = false;
    // final norm + lm_head on head_dev → last token's logits → host.
    {
        const uint32_t hd = plan_.head_dev;
        Workspace& w = ws_[hd];
        auto& q = fleet_->dev(hd).queue();
        if (prof) { q.wait(); pf_last = pclk::now(); }
        // Spec conditioning: final residual BEFORE output_norm, all T rows.
        if (hidden_pre_norm_dev)
            q.memcpy(hidden_pre_norm_dev, w.x, uint64_t(T) * H * sizeof(sycl::half));
        DPE(hd, kNorm, rms_norm_f32w(q, w.x, output_norm_, w.x_normed, T, H, eps));
        if (all_logits_dev) {
            // Spec verify: lm_head over ALL T rows (batched int-dot via
            // spec_verify_gemv_) → [T, vocab]; the host row is the last one.
            sgemv(hd, w.x_normed, output_, all_logits_dev, H, V, T).wait();
            fleet_->dev(hd).d2h(out_logits_host, all_logits_dev + uint64_t(T - 1) * V,
                                uint64_t(V) * sizeof(sycl::half));
        } else {
        const sycl::half* last = w.x_normed + uint64_t(T - 1) * H;
        sycl::half* d_logits = w.logits;   // persistent [V] (ensure_ws)
        if (!d_logits) return "logits alloc failed";
        // lm_head is a single-vector GEMV → sgemv with T=1 (Q8_0-SoA int-dot when packed).
        sgemv(hd, last, output_, d_logits, H, V, 1).wait();
        g_dp27.sync(hd);
        fleet_->dev(hd).d2h(out_logits_host, d_logits, uint64_t(V) * sizeof(sycl::half));
        }
        mark(q, pf_head);   // final norm + lm_head + logits bounce
        g_dp27.phase(DecodeProf::kHead);
    }
    g_dp27.end();

    if (prof) {
        pf_total += pms(pf_t0, pclk::now());
        pf_tok += T; pf_calls++;
        const double summed = pf_dn + pf_attn + pf_ffn + pf_head;
        pf_other = pf_total - summed;
        if (pf_calls % 32 == 0) {
            auto pct = [&](double x) { return pf_total > 0 ? 100.0 * x / pf_total : 0.0; };
            std::fprintf(stderr,
                "\n[qwen35split PROFILE] calls=%llu tok=%llu (wait-bracketed; relative)\n"
                "  total       %8.2f ms  (%.2f ms/tok = %.1f tok/s instrumented)\n"
                "  DeltaNet    %8.2f ms  %5.1f%%\n"
                "  full-attn   %8.2f ms  %5.1f%%\n"
                "  dense FFN   %8.2f ms  %5.1f%%\n"
                "  head+bounce %8.2f ms  %5.1f%%\n"
                "  other       %8.2f ms  %5.1f%%\n",
                (unsigned long long)pf_calls, (unsigned long long)pf_tok,
                pf_total, pf_total / double(pf_tok), 1000.0 * double(pf_tok) / pf_total,
                pf_dn, pct(pf_dn), pf_attn, pct(pf_attn), pf_ffn, pct(pf_ffn),
                pf_head, pct(pf_head), pf_other, pct(pf_other));
        }
    }
    return {};
}

// ===========================================================================
// SLOT BANKS + BATCHED MULTI-SEQUENCE DECODE (decode-throughput campaign 2a).
//
// A bank holds a full per-card (KvCache @ slot_ctx, DeltaNetState) pair.
// Prefill stays on the live kv_/dn_ singletons; bank_store() captures a
// finished prefill device-to-device; forward_slots() then decodes N slots per
// step reading/advancing state IN the banks. Kernel choices mirror the
// spec-verify configuration, whose per-row leaves are documented bit-identical
// to sequential T=1 steps — so a batched step equals N solo steps bit-for-bit
// on the Q8-packed model (the plain sgemv fallbacks below keep other dtypes
// functional without that guarantee).
// ===========================================================================
std::string Qwen35SplitModel::alloc_slot_banks(uint32_t n_slots, uint32_t slot_ctx) {
    free_slot_banks();
    if (n_slots == 0) return {};
    // ws_ scratch (FA2 partials etc.) is sized by the LIVE max_ctx; a deeper
    // slot_ctx would undersize it inside forward_slots (gate finding 2).
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (kv_[dev].ready() && slot_ctx > kv_[dev].config().max_ctx)
            return "alloc_slot_banks: slot_ctx " + std::to_string(slot_ctx) +
                   " exceeds live max_ctx " + std::to_string(kv_[dev].config().max_ctx);
    bank_kv_.resize(n_slots);
    bank_dn_.resize(n_slots);
    for (uint32_t s = 0; s < n_slots; ++s) {
        bank_kv_[s].resize(n_dev_);
        bank_dn_[s].resize(n_dev_);
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            DeviceAllocator& a = fleet_->dev(dev);
            if (kv_[dev].ready()) {
                KvCacheConfig kc = kv_[dev].config();
                kc.max_ctx  = slot_ctx;
                kc.use_int8 = false;               // banks are fp16-only (v1)
                if (auto e = bank_kv_[s][dev].init(a, kc); !e.empty())
                    return "slot bank " + std::to_string(s) + " kv dev " +
                           std::to_string(dev) + ": " + e;
            }
            if (dn_[dev].ready()) {
                if (auto e = bank_dn_[s][dev].init(a, dn_[dev].config()); !e.empty())
                    return "slot bank " + std::to_string(s) + " dn dev " +
                           std::to_string(dev) + ": " + e;
            }
        }
    }
    {
        auto& q = fleet_->dev(plan_.head_dev).queue();
        d_slot_logits_ = sycl::malloc_device<sycl::half>(
            uint64_t(n_slots) * cfg_.dense.vocab, q);
        if (!d_slot_logits_) { free_slot_banks(); return "slot logits alloc failed"; }
    }
    n_banks_  = n_slots;
    slot_ctx_ = slot_ctx;
    return {};
}

void Qwen35SplitModel::free_slot_banks() {
    bank_kv_.clear();
    bank_dn_.clear();
    if (d_slot_logits_ && fleet_)
        sycl::free(d_slot_logits_, fleet_->dev(plan_.head_dev).queue());
    d_slot_logits_ = nullptr;
    n_banks_ = 0;
    slot_ctx_ = 0;
}

std::string Qwen35SplitModel::bank_store(uint32_t slot, uint32_t depth) {
    if (slot >= n_banks_)  return "bank_store: bad slot " + std::to_string(slot);
    if (depth > slot_ctx_) return "bank_store: depth " + std::to_string(depth) +
                                  " exceeds slot_ctx " + std::to_string(slot_ctx_);
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        sycl::queue& q = fleet_->dev(dev).queue();
        if (kv_[dev].ready())
            if (auto e = bank_kv_[slot][dev].copy_prefix_from(q, kv_[dev], depth); !e.empty())
                return "bank_store kv dev " + std::to_string(dev) + ": " + e;
        if (dn_[dev].ready())
            if (auto e = bank_dn_[slot][dev].copy_from(q, dn_[dev]); !e.empty())
                return "bank_store dn dev " + std::to_string(dev) + ": " + e;
        q.wait();
    }
    return {};
}

std::string Qwen35SplitModel::bank_load(uint32_t slot, uint32_t depth) {
    if (slot >= n_banks_)  return "bank_load: bad slot " + std::to_string(slot);
    if (depth > slot_ctx_) return "bank_load: depth exceeds slot_ctx";
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        sycl::queue& q = fleet_->dev(dev).queue();
        if (kv_[dev].ready())
            if (auto e = kv_[dev].copy_prefix_from(q, bank_kv_[slot][dev], depth); !e.empty())
                return "bank_load kv dev " + std::to_string(dev) + ": " + e;
        if (dn_[dev].ready())
            if (auto e = dn_[dev].copy_from(q, bank_dn_[slot][dev]); !e.empty())
                return "bank_load dn dev " + std::to_string(dev) + ": " + e;
        q.wait();
    }
    return {};
}

// Per-card layer walk for one GROUP of decode slots. Pure ENQUEUE on the
// card's in-order queue (no host waits) so the caller can pipeline the two
// cards. Assumes ws_[dev].x holds the group's residual rows and
// ws_[dev].positions the group's per-slot positions. Kernel choices mirror
// spec-verify (per-row-exact leaves) — the caller holds spec_verify_gemv_.
std::string Qwen35SplitModel::stage_card_slots(uint32_t dev, uint32_t T,
                                               const uint32_t* positions,
                                               const uint32_t* slots) {
    // P4 B18: the walk is stage_card_rows over the slots' banks (a bank's KvCache max_ctx is slot_ctx_: the same KV layout and
    // attention arguments as before; sgemv_rows under spec_verify_gemv_ is sgemv)
    if (T == 0 || T > kMaxSlots) return "stage_card_slots: " + std::to_string(T) + " rows";
    KvCache* kv[kMaxSlots];
    DeltaNetState* dn[kMaxSlots];
    for (uint32_t i = 0; i < T; ++i) { kv[i] = &bank_kv_[slots[i]][dev]; dn[i] = &bank_dn_[slots[i]][dev]; }
    return stage_card_rows(dev, T, positions, kv, dn);
}

// Only grouped verification and stage_card_rows call this quantized single-product consumer.
sycl::event Qwen35SplitModel::rows_q8_product(uint32_t dev, const SplitW& w, sycl::half* out,
                                            uint32_t K, uint32_t N, uint32_t T) {
    auto& q = fleet_->dev(dev).queue();
    static const bool experiment = [] {
        const char* x = std::getenv("IE_QWEN35_ROWS_EXACT_XMX");
        const char* s = std::getenv("IE_QWEN35_ROWS_S8_MIN");
        return x && !std::strcmp(x, "1") && s && !std::strcmp(s, "0");
    }();
    const bool xmx = experiment && tp_ && cfg_.dense.hidden == 5120 && cfg_.dense.ffn == 17408 &&
        &w != &output_ && w.K == K && w.N == N && T >= 6 && T <= 16 && q27_xmx_shape(K, N);
    static const bool allow_paired = [] {
        const char* v = std::getenv("IE_QWEN35_ROWS_XMX_PAIRED");
        return !v || !std::strcmp(v, "1"); // only consulted inside the opt-in exact-XMX arm
    }();
    ProjectionLeaf leaf = ProjectionLeaf::dp4a;
    if (xmx) leaf = allow_paired && q27_xmx_paired_shape(K, N, T) ? ProjectionLeaf::paired : ProjectionLeaf::xmx;
    auto product = leaf == ProjectionLeaf::paired ? gemv_q8_exact_xmx_paired : gemv_q8_exact_xmx;
    auto event = xmx ? product(q, act_q8_[dev], w.q8_qs, w.q8_d, out, K, N, T)
                     : gemv_q8_0_soa_q8_batched_sel(q, act_q8_[dev], w.q8_qs, w.q8_d, out, K, N, T);
    if (projection_counts && tp_) projection_counts->add(dev, K, N, T, leaf);
    return event;
}

// P4 B18: the batched int-dot route forward_slots forces through spec_verify_gemv_ (sgemv's verify branch), without the
// model-wide flag: a lane pipe's other card may be running a prefill piece, whose T > 1 sgemv must keep the prefill route.
sycl::event Qwen35SplitModel::sgemv_rows(uint32_t dev, const sycl::half* A, const SplitW& w, sycl::half* out, uint32_t K,
                                         uint32_t N, uint32_t T) {
    if (w.q8_qs && T >= 2 && T <= 16) {
        auto& q = fleet_->dev(dev).queue();
        if (rows_s8_min() && T >= rows_s8_min()) { sycl::event e8; if (s8_rows(dev, A, w, out, K, N, T, e8)) return e8; }
        quantize_q8_1(q, A, act_q8_[dev], uint32_t(uint64_t(T) * K));
        return rows_q8_product(dev, w, out, K, N, T);
    }
    if (w.kq_lo && T <= 16) return kq_gemv(dev, A, w, out, K, N, T);
    return sgemv(dev, A, w, out, K, N, T);
}

// P4 B21: the c32 K-quant GEMV for T rows (T <= 16: act_q8_ holds 16 rows of Kmax/32 blocks). T = 1 (sgemv's decode) and
// T >= 2 (the rows / verify) are one kernel template, so a row's result does not depend on T.
sycl::event Qwen35SplitModel::kq_gemv(uint32_t dev, const sycl::half* A, const SplitW& w, sycl::half* out, uint32_t K,
                                      uint32_t N, uint32_t T, bool act_ready) {
    auto& q = fleet_->dev(dev).queue();
    if (!act_ready) DPE(dev, kQuant, quantize_q8_1(q, A, act_q8_[dev], uint32_t(uint64_t(T) * K)));
    sycl::event e;
    if (w.kq == DType::kQ6_K)
        e = gemv_q6k_c32_q8(q, act_q8_[dev], w.kq_lo, static_cast<const uint8_t*>(w.kq_hi),
                            static_cast<const int8_t*>(w.kq_sc), static_cast<const uint16_t*>(w.kq_d), out, K, N, T);
    else if (w.kq == DType::kQ5_K)
        e = gemv_q5k_c32_q8(q, act_q8_[dev], w.kq_lo, static_cast<const uint32_t*>(w.kq_hi),
                            static_cast<const uint16_t*>(w.kq_sc), static_cast<const uint32_t*>(w.kq_d), out, K, N, T);
    else
        e = gemv_q4k_c32_q8(q, act_q8_[dev], w.kq_lo, static_cast<const uint16_t*>(w.kq_sc),
                            static_cast<const uint32_t*>(w.kq_d), out, K, N, T);
    if (g_dp27.active()) g_dp27.tag(dev, e, DecodeProf::kGemv);
    return e;
}

// P4 B18: stage_card_slots' walk (its body moved here verbatim but for the row state) over any rows' state: row i's conv /
// DeltaNet state is dn[i], its KV kv[i] (layout and attention bound by kv[i]'s own max_ctx), its position positions[i].
std::string Qwen35SplitModel::stage_card_rows(uint32_t dev, uint32_t T, const uint32_t* positions, KvCache* const* kv,
                                              DeltaNetState* const* dn) {
    const Qwen35Config& C = wcfg();   // one card's dimensions (tensor parallel: half the heads / FFN)
    const DenseConfig& dc = C.dense;
    const uint32_t H     = dc.hidden;
    const uint32_t HD    = dc.head_dim;
    const uint32_t N_q   = dc.n_q_heads * HD;
    const uint32_t N_qg  = N_q * 2u;
    const uint32_t N_kv  = dc.n_kv_heads * HD;
    const uint32_t F     = dc.ffn;
    const uint32_t rope_n = dc.rope_dim;
    const float    eps   = dc.rms_eps;
    const uint32_t n_layers = C.n_transformer_layers();
    Workspace& w = ws_[dev];
    auto& q = fleet_->dev(dev).queue();
    static const bool dec_vec = []{
        const char* e = std::getenv("IE_Q35_FA2_VEC");
        return !e || std::atoi(e) != 0;
    }();
    // P4 B26: the T rows' decode attention as one launch per pass per kernel kind (IE_Q35_ROWS_ATTN=0: the per-row loop
    // below). The plan is built once per group: row i keeps the kernel the loop would give it (XMX / vec / the dispatcher)
    // on its own bank, so the bytes are the loop's; each layer runs from the plan with its KV slot.
    FaDecodeRowsPlan rows_plan;
    bool rows_on = false;
    if (q35::rows_attn() && T >= 2 && T <= kMaxRows && dev < rows_partials_.size() && rows_partials_[dev] && rows_table_[dev]) {
        FaDecodeRow rows[kMaxRows];
        for (uint32_t i = 0; i < T; ++i) {
            const KvCache& bkv = *kv[i];
            const uint32_t row_ctx = bkv.config().max_ctx;
            rows[i].k_base = bkv.k_ptr();
            rows[i].v_base = bkv.v_ptr();
            rows[i].layer_stride = uint64_t(dc.n_kv_heads) * row_ctx * HD;
            rows[i].start_pos = positions[i];
            rows[i].max_ctx = row_ctx;
            rows[i].kind = q35::xmx_decode(positions[i], row_ctx) ? FaDecodeKind::kXmx
                         : dec_vec ? FaDecodeKind::kVec : FaDecodeKind::kAuto;
        }
        rows_on = fa2_decode_rows_plan(q, rows, T, dc.n_q_heads, dc.n_kv_heads, HD, rows_partials_floats_, rows_table_[dev], rows_plan);
        static const bool logged = [&] {
            std::fprintf(stderr, "[qwen35split] rows decode attention: %s (P4 B26: one launch per pass per kernel kind over the "
                         "group's rows; IE_Q35_ROWS_ATTN=0 = the per-row loop)\n", rows_on ? "batched" : "per-row (plan not batched)");
            return true;
        }();
        (void)logged;
    }

    for (uint32_t L = 0; L < n_layers; ++L) {
        if (!on_dev(L, dev)) continue;
        const LayerW& w_l = lay(dev, L);
        rms_norm_f32w(q, w.x, w_l.attn_norm, w.x_normed, T, H, eps);

        if (w_l.is_linear) {
            const uint32_t SKH = C.ssm_n_k_heads;
            const uint32_t SVH = C.ssm_n_v_heads;
            const uint32_t SHD = C.ssm_state;
            const uint32_t SI  = C.ssm_inner;
            const uint32_t conv_ch = SI + 2u * SKH * SHD;
            const uint32_t kw  = SKH * SHD;
            const uint32_t rep = SVH / SKH;
            const float qscale = 1.0f / sycl::sqrt(float(SHD));
            const uint64_t Vd  = uint64_t(SVH) * SHD;

            sgemv_rows(dev, w.x_normed, w_l.attn_qkv, w.dn_qkv, H, conv_ch, T);
            for (uint32_t i = 0; i < T; ++i) {
                DeltaNetState& bdn = *dn[i];
                sycl::half* conv_state = bdn.conv_state_ptr() +
                    uint64_t(dn_local_[L]) * bdn.conv_elems_per_layer();
                depthwise_conv1d_causal(q,
                    w.dn_qkv  + uint64_t(i) * conv_ch, w_l.ssm_conv1d_fp16,
                    conv_state,
                    w.dn_conv + uint64_t(i) * conv_ch,
                    /*T=*/1, conv_ch, C.ssm_conv_kernel);
            }
            cast_qkv_split_fp16_to_fp32(q, w.dn_conv, w.dn_qpre, w.dn_kpre,
                                        w.dn_vpre, T, kw, SI);
            l2_norm_scale(q, w.dn_qpre, w.dn_qpre, T * SKH, SHD, qscale, 1e-6f);
            l2_norm_scale(q, w.dn_kpre, w.dn_kpre, T * SKH, SHD, 1.0f,   1e-6f);
            repeat_interleave_heads(q, w.dn_qpre, w.dn_qrep, T, SKH, SHD, rep);
            repeat_interleave_heads(q, w.dn_kpre, w.dn_krep, T, SKH, SHD, rep);
            const uint32_t SVHp = ((SVH + 63u) / 64u) * 64u;
            if (w_l.ssm_alpha.dt == DType::kF16 && w_l.ssm_beta.dt == DType::kF16) {
                gemv_fp16_rows_dual(q, w.x_normed, H,
                    static_cast<const sycl::half*>(w_l.ssm_alpha.p), w.dn_alpha64,
                    static_cast<const sycl::half*>(w_l.ssm_beta.p),  w.dn_beta64,
                    SVHp, H, SVHp, T);
            } else {
                for (uint32_t t = 0; t < T; ++t) {
                    dense::gemv_q_T(q, w.x_normed + uint64_t(t) * H, w_l.ssm_alpha,
                                    w.dn_alpha64 + uint64_t(t) * SVHp, H, SVHp, 1);
                    dense::gemv_q_T(q, w.x_normed + uint64_t(t) * H, w_l.ssm_beta,
                                    w.dn_beta64 + uint64_t(t) * SVHp, H, SVHp, 1);
                }
            }
            extract_cols(q, w.dn_alpha64, w.dn_alpha_h, T, SVH, SVHp);
            extract_cols(q, w.dn_beta64,  w.dn_beta_h,  T, SVH, SVHp);
            compute_g_beta_h16(q, w.dn_alpha_h, w.dn_beta_h, w_l.ssm_a,
                               w_l.ssm_dt_bias, w.dn_g, w.dn_beta, T, SVH);
            for (uint32_t i = 0; i < T; ++i) {
                DeltaNetState& bdn = *dn[i];
                float* state_slot = bdn.state_ptr() +
                    uint64_t(dn_local_[L]) * bdn.state_elems_per_layer();
                deltanet_recurrence(q,
                    w.dn_qrep + uint64_t(i) * Vd, w.dn_krep + uint64_t(i) * Vd,
                    w.dn_vpre + uint64_t(i) * Vd,
                    w.dn_g + uint64_t(i) * SVH,  w.dn_beta + uint64_t(i) * SVH,
                    state_slot, w.dn_out + uint64_t(i) * Vd,
                    /*B=*/1, /*T=*/1, SVH, SHD, SHD);
            }
            if (T >= 2 && T <= 16 && w_l.attn_gate.q8_qs && w_l.attn_qkv.int_dot() &&
                !(rows_s8_min() && T >= rows_s8_min())) {   // neither a dense fallback nor matrix-engine QKV prepares act_q8_
                rows_q8_product(dev, w_l.attn_gate, w.dn_z, H, SI, T);
            } else {
                sgemv_rows(dev, w.x_normed, w_l.attn_gate, w.dn_z, H, SI, T);
            }
            gated_rms_norm(q, w.dn_out, w.dn_z, w_l.ssm_norm_fp16, w.dn_qkv,
                           T * SVH, SHD, eps);
            sgemv_rows(dev, w.dn_qkv, w_l.ssm_out, w.attn_block, SI, H, T);
        } else {
            if (T >= 2 && T <= 16 && !(rows_s8_min() && T >= rows_s8_min()) &&
                w_l.attn_q.q8_qs && w_l.attn_k.q8_qs && w_l.attn_v.q8_qs) {
                quantize_q8_1(q, w.x_normed, act_q8_[dev],
                              uint32_t(uint64_t(T) * H));
                rows_q8_product(dev, w_l.attn_q, w.qg, H, N_qg, T);
                split_q_gate_per_head(q, w.qg, w.q, w.gate, T, dc.n_q_heads, HD);
                gemv_q8_0_soa_q8_batched_dual_sel(q, act_q8_[dev],
                    w_l.attn_k.q8_qs, w_l.attn_k.q8_d, w.k,
                    w_l.attn_v.q8_qs, w_l.attn_v.q8_d, w.v, H, N_kv, T);
            } else {
                sgemv_rows(dev, w.x_normed, w_l.attn_q, w.qg, H, N_qg, T);
                split_q_gate_per_head(q, w.qg, w.q, w.gate, T, dc.n_q_heads, HD);
                sgemv_rows(dev, w.x_normed, w_l.attn_k, w.k, H, N_kv, T);
                sgemv_rows(dev, w.x_normed, w_l.attn_v, w.v, H, N_kv, T);
            }
            rms_norm_f32w(q, w.q, w_l.attn_q_norm, w.q, T * dc.n_q_heads,  HD, eps);
            rms_norm_f32w(q, w.k, w_l.attn_k_norm, w.k, T * dc.n_kv_heads, HD, eps);
            rope_partial(q, w.q, w.positions, w.q, T, dc.n_q_heads,  HD, rope_n, dc.rope_theta);
            rope_partial(q, w.k, w.positions, w.k, T, dc.n_kv_heads, HD, rope_n, dc.rope_theta);
            const uint32_t li = kv_local_[L];
            if (rows_on) {   // P4 B26 (the plan above)
                full_attention_fa2_decode_rows(q, rows_plan, w.q, w.k, w.v, w.attn_out, rows_partials_[dev], li);
                for (uint32_t i = 0; i < T; ++i) kv[i]->set_length(li, positions[i] + 1);
            } else
            for (uint32_t i = 0; i < T; ++i) {
                KvCache& bkv = *kv[i];
                const uint32_t row_ctx = bkv.config().max_ctx;   // (a bank's is the slot context)
                const uint64_t row_layer_kv = uint64_t(dc.n_kv_heads) * row_ctx * HD;
                sycl::half* kc = bkv.k_ptr() + row_layer_kv * li;
                sycl::half* vc = bkv.v_ptr() + row_layer_kv * li;
                if (q35::xmx_decode(positions[i], row_ctx))   // P4 B23: per row, the T == 1 decode's choice
                    full_attention_fa2_decode_xmx(q,
                        w.q + uint64_t(i) * N_q, w.k + uint64_t(i) * N_kv,
                        w.v + uint64_t(i) * N_kv, kc, vc,
                        w.attn_out + uint64_t(i) * N_q, w.attn_partials,
                        positions[i], dc.n_q_heads, dc.n_kv_heads, HD, row_ctx);
                else if (dec_vec)
                    full_attention_fa2_decode_vec(q,
                        w.q + uint64_t(i) * N_q, w.k + uint64_t(i) * N_kv,
                        w.v + uint64_t(i) * N_kv, kc, vc,
                        w.attn_out + uint64_t(i) * N_q, w.attn_partials,
                        positions[i], dc.n_q_heads, dc.n_kv_heads, HD, row_ctx);
                else
                    full_attention_fa2_decode(q,
                        w.q + uint64_t(i) * N_q, w.k + uint64_t(i) * N_kv,
                        w.v + uint64_t(i) * N_kv, kc, vc,
                        w.attn_out + uint64_t(i) * N_q, w.attn_partials,
                        positions[i], dc.n_q_heads, dc.n_kv_heads, HD, row_ctx);
                bkv.set_length(li, positions[i] + 1);
            }
            sigmoid_gate(q, w.attn_out, w.gate, w.attn_out, uint64_t(T) * N_q);
            sgemv_rows(dev, w.attn_out, w_l.attn_output, w.attn_block, N_q, H, T);
        }

        tp_ar(dev, w.attn_block, uint64_t(T) * H);
        residual_add_rms_norm_fused(q, w.x, w.attn_block, w_l.post_attn_norm,
                                    w.x_normed, T, H, eps);
        if (T >= 2 && T <= 16 && !(rows_s8_min() && T >= rows_s8_min()) && w_l.ffn_gate.q8_qs && w_l.ffn_up.q8_qs) {
            quantize_q8_1(q, w.x_normed, act_q8_[dev],
                          uint32_t(uint64_t(T) * H));
            gemv_q8_0_soa_q8_batched_dual_sel(q, act_q8_[dev],
                w_l.ffn_gate.q8_qs, w_l.ffn_gate.q8_d, w.ffn_gate,
                w_l.ffn_up.q8_qs,   w_l.ffn_up.q8_d,   w.ffn_up,
                H, F, T);
        } else {
            sgemv_rows(dev, w.x_normed, w_l.ffn_gate, w.ffn_gate, H, F, T);
            sgemv_rows(dev, w.x_normed, w_l.ffn_up,   w.ffn_up,   H, F, T);
        }
        swiglu(q, w.ffn_gate, w.ffn_up, w.ffn_h, uint64_t(T) * F);
        sgemv_rows(dev, w.ffn_h, w_l.ffn_down, w.attn_block, F, H, T);
        tp_ar(dev, w.attn_block, uint64_t(T) * H);
        residual_add(q, w.x, w.attn_block, w.x, uint64_t(T) * H);
    }
    return {};
}

std::string Qwen35SplitModel::forward_slots(uint32_t N, const int32_t* ids,
                                            const uint32_t* positions,
                                            const uint32_t* slots,
                                            sycl::half* out_logits_host) {
    if (tp_) return "forward_slots: the slot banks (IE_QWEN35_LANES=0) do not run tensor parallel; the request lanes (the default) do";
    if (N == 0)         return "forward_slots: N == 0";
    if (N > n_banks_)   return "forward_slots: N exceeds allocated banks";
    if (N > kMaxSlots)  return "forward_slots: N > 16 (batched int-dot leaf cap)";
    if (!d_slot_logits_) return "forward_slots: banks not allocated";
    for (uint32_t i = 0; i < N; ++i) {
        if (slots[i] >= n_banks_)
            return "forward_slots: bad slot index " + std::to_string(slots[i]);
        if (positions[i] >= slot_ctx_)
            return "forward_slots: slot position exceeds slot_ctx";
        for (uint32_t j = 0; j < i; ++j)
            if (slots[j] == slots[i])
                return "forward_slots: duplicate slot " + std::to_string(slots[i]);
    }
    const DenseConfig& dc = cfg_.dense;
    const uint32_t H = dc.hidden, V = dc.vocab;
    const float eps = dc.rms_eps;

    // Force sgemv's batched W8A8 int-dot dispatch for every projection (the
    // T>=2 non-verify default is the prefill dequant+fp16-GEMM route —
    // numerically different from solo decode and catastrophically slower).
    const bool saved_verify_ = spec_verify_gemv_;
    spec_verify_gemv_ = true;
    struct VerifyRestore { bool* f; bool v; ~VerifyRestore() { *f = v; } }
        verify_restore_{&spec_verify_gemv_, saved_verify_};

    if (ws_.size() != n_dev_) ws_.assign(n_dev_, {});
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (auto m = ensure_ws(dev, N); !m.empty()) return m;

    auto embed_group = [&](sycl::queue& q0, const int32_t* g_ids, uint32_t n) -> std::string {
        int32_t* d_ids = ws_[plan_.embed_dev].ids;
        if (!d_ids) return "d_ids alloc failed";
        fleet_->dev(plan_.embed_dev).h2d_async(d_ids, g_ids, n * sizeof(int32_t));   // no host wait, as before
        if (token_embd_dtype_ == DType::kQ4_K)
            embedding_lookup_q4k(q0, d_ids, token_embd_, ws_[plan_.embed_dev].x, n, H);
        else if (token_embd_dtype_ == DType::kQ8_0)
            embedding_lookup_q8_0(q0, d_ids, token_embd_, ws_[plan_.embed_dev].x, n, H);
        else if (token_embd_dtype_ == DType::kQ5_K)
            embedding_lookup_q5k(q0, d_ids, token_embd_, ws_[plan_.embed_dev].x, n, H);
        else
            embedding_lookup_q6k(q0, d_ids, token_embd_, ws_[plan_.embed_dev].x, n, H);
        return {};
    };
    auto upload_pos = [&](sycl::queue&, uint32_t dev, const uint32_t* g_pos, uint32_t n) {
        std::vector<int32_t> pos(n);
        for (uint32_t t = 0; t < n; ++t) pos[t] = int32_t(g_pos[t]);
        fleet_->dev(dev).h2d(ws_[dev].positions, pos.data(), n * sizeof(int32_t));
    };

    // ---- 2-card GROUP PIPELINE — MEASURED SLOWER, kept OPT-IN ONLY so the
    // negative result isn't re-discovered (2026-08-26: 128.1 vs 118.8 ms/step
    // at N=4/14K). Splitting the batch into groups makes each card read its
    // full weight set once PER GROUP (T=2 twice instead of T=4 once) — the
    // doubled weight traffic outweighs the card-overlap win while weights
    // dominate the step. IE_QWEN35_SLOTS_PIPELINE=1 enables. ----
    static const bool pipe_on = std::getenv("IE_QWEN35_SLOTS_PIPELINE") != nullptr;
    if (pipe_on && N >= 2 && n_dev_ == 2 && plan_.embed_dev == 0 && plan_.head_dev == 1) {
        auto& q0 = fleet_->dev(0).queue();
        auto& q1 = fleet_->dev(1).queue();
        const uint32_t nA = (N + 1) / 2;
        const uint32_t off[2] = {0, nA};
        const uint32_t cnt[2] = {nA, N - nA};
        for (int g = 0; g < 2; ++g) {
            const uint32_t n = cnt[g];
            if (n == 0) break;
            const uint32_t o = off[g];
            upload_pos(q0, 0, positions + o, n);
            if (auto m = embed_group(q0, ids + o, n); !m.empty()) return m;
            if (auto m = stage_card_slots(0, n, positions + o, slots + o); !m.empty()) return m;
            // 2026-10-20: through the source card's pinned stage (was a pageable static vector and an async feed from it);
            // blocking, so card 1 finishes the previous group first -- this opt-in path was already the slower one
            fleet_->copy_across(0, ws_[1].x, 1, ws_[0].x, uint64_t(n) * H * sizeof(sycl::half));
            upload_pos(q1, 1, positions + o, n);
            if (auto m = stage_card_slots(1, n, positions + o, slots + o); !m.empty()) return m;
            // head for this group (q1 in-order → after the group's layers)
            rms_norm_f32w(q1, ws_[1].x, output_norm_, ws_[1].x_normed, n, H, eps);
            sgemv(1, ws_[1].x_normed, output_, d_slot_logits_ + uint64_t(o) * V, H, V, n);
        }
        q1.wait();
        if (out_logits_host)
            fleet_->dev(1).d2h(out_logits_host, d_slot_logits_, uint64_t(N) * V * sizeof(sycl::half));
        return {};
    }

    // ---- serial fallback (N==1, other topologies, or kill switch) ----
    upload_pos(fleet_->dev(0).queue(), 0, positions, N);
    if (n_dev_ > 1) upload_pos(fleet_->dev(1).queue(), 1, positions, N);
    {
        auto& q0 = fleet_->dev(plan_.embed_dev).queue();
        if (auto m = embed_group(q0, ids, N); !m.empty()) return m;
        q0.wait();
    }
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        auto& q = fleet_->dev(dev).queue();
        if (dev > 0)
            fleet_->copy_across(dev - 1, ws_[dev].x, dev, ws_[dev - 1].x,
                                uint64_t(N) * H * sizeof(sycl::half));
        if (auto m = stage_card_slots(dev, N, positions, slots); !m.empty()) return m;
        q.wait();
    }
    {
        const uint32_t hd = plan_.head_dev;
        Workspace& w = ws_[hd];
        auto& q = fleet_->dev(hd).queue();
        rms_norm_f32w(q, w.x, output_norm_, w.x_normed, N, H, eps);
        sgemv(hd, w.x_normed, output_, d_slot_logits_, H, V, N).wait();
        if (out_logits_host)
            fleet_->dev(hd).d2h(out_logits_host, d_slot_logits_, uint64_t(N) * V * sizeof(sycl::half));
    }
    return {};
}

// ===========================================================================
// P4 B18: REQUEST LANES (docs/lanes/LANES_SERVE.md) -- the shared lanes module's view of the 27B split. A lane is one
// sequence's KV + DeltaNet state on every card (lane 0 = kv_/dn_). A lane step runs --parallel 1's launches for its piece: a
// prefill piece forward_pipelined's per-chunk walk (stage_card_prefill on the lane), a decode row forward_slots' walk
// (stage_card_rows), G decode rows of G lanes forward_slots' batched walk. Nothing here touches the slot banks.
// ===========================================================================
std::string Qwen35SplitModel::init_lanes(uint32_t n_lanes, uint32_t lane_ctx, uint32_t max_rows, uint64_t reserve_bytes,
                                         LanesAutoFit* fit) {
    if (fit) fit->cards.clear();
    else if (n_lanes < 2) return {};
    if (!fleet_ || n_dev_ < 1 || n_dev_ > 2 || plan_.embed_dev != 0 || plan_.head_dev != n_dev_ - 1)   // (P4 B58: one card = one stage; tensor parallel 2026-11-28: the head on card 1 too, so the cards' free memory is even)
        return "request lanes need the one- or two-card plan (embedding on card 0, head on the last card)";
    if (!lane_kv_.empty()) return "request lanes are already allocated";
    if (n_lanes > kMaxRows) return "request lanes: " + std::to_string(n_lanes) + " lanes, at most " + std::to_string(kMaxRows);
    if (lane_ctx < 9 || lane_ctx > max_ctx_)
        return "lane context " + std::to_string(lane_ctx) + " outside [9, " + std::to_string(max_ctx_) + "]";
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (kv_[dev].ready() && kv_[dev].is_int8()) return "request lanes do not support --int8-kv";
    // the workspace for the largest step first (it only grows): a prefill piece and a whole rows group, so no stage thread
    // ever grows it mid-pipe (B14 gate #6's rule)
    if (ws_.size() != n_dev_) ws_.assign(n_dev_, {});
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (auto m = ensure_ws(dev, std::max<uint32_t>(max_rows, kMaxRows)); !m.empty()) return m;
    // and the prefill dequant scratch at its full size (sgemv grows it at a card's first prefill piece: never on a stage
    // thread mid-pipe, and counted in the free memory below)
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        uint64_t need = 0;
        for (uint32_t L = 0; L < layers_.size(); ++L) {
            if (!on_dev(L, dev)) continue;
            const LayerW& l = lay(dev, L);
            for (const SplitW* w : {&l.ffn_gate, &l.ffn_up, &l.ffn_down, &l.attn_q, &l.attn_k, &l.attn_v, &l.attn_output,
                                    &l.attn_qkv, &l.attn_gate, &l.ssm_out})
                if (w->q8_qs || w->kq_lo) need = std::max<uint64_t>(need, uint64_t(w->K) * w->N);   // (B21: c32 dequants too)
        }
        if (need > prefill_bt_cap_[dev]) {
            if (prefill_bt_[dev]) fleet_->dev(dev).free(prefill_bt_[dev]);
            prefill_bt_[dev] = static_cast<sycl::half*>(fleet_->dev(dev).malloc(need * sizeof(sycl::half)));
            prefill_bt_cap_[dev] = prefill_bt_[dev] ? need : 0;
            if (!prefill_bt_[dev]) return "request lanes: the prefill dequant scratch alloc failed on card " + std::to_string(dev);
        }
        std::fprintf(stderr, "[qwen35split] card %u prefill dequant scratch %.3f GiB (allocated before the lanes' free-memory check)\n",
                     dev, double(prefill_bt_cap_[dev]) * sizeof(sycl::half) / double(1ull << 30));
    }
    lane_bytes_.assign(n_dev_, 0);
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        Q35mLaneShape sh;
        if (kv_[dev].ready()) {
            const auto& kc = kv_[dev].config();
            sh.n_full = kc.n_layers_full; sh.n_kv_heads = kc.n_kv_heads; sh.head_dim = kc.head_dim;
        }
        if (dn_[dev].ready()) {
            const auto& dc = dn_[dev].config();
            sh.n_lin = dc.n_layers_linear; sh.v_heads = dc.n_v_heads; sh.k_head_dim = dc.k_head_dim; sh.v_head_dim = dc.v_head_dim;
            sh.conv_channels = dc.conv_channels; sh.conv_kernel = dc.conv_kernel;
        }
        lane_bytes_[dev] = q35m_lane_bytes(sh, lane_ctx);
        const sycl::device dv = fleet_->dev(dev).device();
        if (!dv.has(sycl::aspect::ext_intel_free_memory)) return "request lanes: card " + std::to_string(dev) + " does not report free memory";
        const uint64_t free_now = dv.get_info<sycl::ext::intel::info::device::free_memory>();
        // the logits buffers allocated below (the head card) and the rows attention partials (P4 B26, every card with a KV
        // cache) come out of the free memory before the reserve is kept
        const uint64_t logits_b = dev == plan_.head_dev ? uint64_t(1 + kMaxRows) * cfg_.dense.vocab * sizeof(sycl::half) : 0ull;
        const uint64_t rows_partials_b = kv_[dev].ready()
            ? uint64_t(kMaxRows) * fa2_decode_rows_partials_floats(wcfg().dense.n_q_heads, wcfg().dense.n_kv_heads, cfg_.dense.head_dim,
                                                                  kv_[dev].config().max_ctx) * sizeof(float)
            : 0ull;
        if (fit) {   // P4 B30: measured here, picked below
            fit->cards.push_back({free_now, lane_bytes_[dev], 0, reserve_bytes + logits_b + rows_partials_b + fit->keep});
            continue;
        }
        if (auto m = q35m_lanes_fit(free_now, lane_bytes_[dev], n_lanes, lane_ctx, reserve_bytes + logits_b + rows_partials_b, dev); !m.empty())
            std::fprintf(stderr, "[lanes] WARNING: %s -- the load goes on as asked (P4 B60: nothing is refused on this measure)\n", m.c_str());
    }
    if (fit) {
        n_lanes = fit->n = lanes_auto_fit(fit->cards, fit->n_max);
        if (n_lanes < 2) { lane_bytes_.clear(); return {}; }   // one lane: nothing allocated (the scratch and workspace keep their size)
    }
    lane_ctx_ = lane_ctx;
    lane_kv_.resize(n_lanes - 1);
    lane_dn_.resize(n_lanes - 1);
    for (uint32_t l = 0; l + 1 < n_lanes; ++l) { lane_kv_[l].resize(n_dev_); lane_dn_[l].resize(n_dev_); }
    // 2026-10-22: a lane's KV and DeltaNet state are allocated when a request first lands on it (lane_ensure, from the
    // lanes' prefix_prepare), not at the load. At the owner's launch (Q8_0, --ctx 222222 --parallel 8 --slot-ctx 60000)
    // the seven idle lanes took 13.3 GiB a card at the load, the MTP rounds were then refused on "32 MiB free" and the
    // prompt cache got 0 GB: the 27B decoded plain (17.5 tok/s against 29 with the rounds) and re-read every turn (4 s).
    // Now the rounds and the cache size themselves on what is free while the lanes are idle; a lane that fills later
    // allocates as asked (the lanes' own policy, P4 B60). IE_QWEN35_LANES_EAGER=1 = every lane at the load, as before.
    lanes_lazy_ = ![] { const char* v = std::getenv("IE_QWEN35_LANES_EAGER"); return v && *v == '1'; }();
    if (lanes_lazy_)
        std::fprintf(stderr, "[qwen35split] lanes 1..%u allocate on their first request (%.3f GiB a lane on card 0; "
                             "IE_QWEN35_LANES_EAGER=1 = at the load)\n", n_lanes - 1, lane_bytes_[0] / 1073741824.0);
    else
        for (uint32_t l = 1; l < n_lanes; ++l)
            if (auto m = lane_ensure(l); !m.empty()) return m;
    auto& hd = fleet_->dev(plan_.head_dev);
    lane_logits_ = static_cast<sycl::half*>(hd.malloc(uint64_t(cfg_.dense.vocab) * sizeof(sycl::half)));
    if (!lane_logits_) return "request lanes: logits buffer alloc failed";
    owned_[plan_.head_dev].push_back(lane_logits_);
    rows_logits_ = static_cast<sycl::half*>(hd.malloc(uint64_t(kMaxRows) * cfg_.dense.vocab * sizeof(sycl::half)));
    if (!rows_logits_) return "request lanes: rows logits buffer alloc failed";
    owned_[plan_.head_dev].push_back(rows_logits_);
    // P4 B26: the rows step's decode-attention partials, one slice per row (sized by lane 0's max_ctx, the largest cache),
    // and its per-group row table
    rows_partials_.assign(n_dev_, nullptr);
    rows_table_.assign(n_dev_, nullptr);
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (!kv_[dev].ready()) continue;
        rows_partials_floats_ = fa2_decode_rows_partials_floats(wcfg().dense.n_q_heads, wcfg().dense.n_kv_heads, cfg_.dense.head_dim,
                                                                kv_[dev].config().max_ctx);
        void* p = fleet_->dev(dev).malloc(uint64_t(kMaxRows) * rows_partials_floats_ * sizeof(float));
        void* t = fleet_->dev(dev).malloc(kFaDecodeRowsTableBytes);
        if (!p || !t) return "request lanes: rows attention partials alloc failed on card " + std::to_string(dev);
        owned_[dev].push_back(p);
        owned_[dev].push_back(t);
        rows_partials_[dev] = static_cast<float*>(p);
        rows_table_[dev] = t;
    }
    lane_vis_.assign(this->n_lanes(), VisStage{});   // (sized once: the stage threads read other lanes' entries)
    return {};
}

bool Qwen35SplitModel::lane_ready(uint32_t lane) const {
    if (lane == 0) return true;
    if (lane > lane_kv_.size()) return false;
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (kv_[dev].ready() && !lane_kv_[lane - 1][dev].ready()) return false;
        if (dn_[dev].ready() && !lane_dn_[lane - 1][dev].ready()) return false;
    }
    return true;
}

std::string Qwen35SplitModel::lane_ensure(uint32_t lane) {
    if (lane == 0) return {};
    if (lane > lane_kv_.size()) return "lane " + std::to_string(lane) + ": no such request lane";
    std::lock_guard<std::mutex> g(lanes_mu_);
    if (lane_ready(lane)) return {};
    const uint32_t l = lane - 1;
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        uint64_t got = 0;
        if (kv_[dev].ready()) {
            if (!lane_kv_[l][dev].ready()) {
                KvCacheConfig kc = kv_[dev].config();
                kc.max_ctx = lane_ctx_;
                if (auto m = lane_kv_[l][dev].init(fleet_->dev(dev), kc); !m.empty())
                    return "lane " + std::to_string(lane) + " kv card " + std::to_string(dev) + ": " + m;
            }
            got += 2 * lane_kv_[l][dev].bytes_per_layer() * kv_[dev].config().n_layers_full;
        }
        if (dn_[dev].ready()) {
            auto& d = lane_dn_[l][dev];
            if (!d.ready())
                if (auto m = d.init(fleet_->dev(dev), dn_[dev].config()); !m.empty())
                    return "lane " + std::to_string(lane) + " deltanet card " + std::to_string(dev) + ": " + m;
            got += d.config().n_layers_linear * (d.state_elems_per_layer() * sizeof(float) + d.conv_elems_per_layer() * sizeof(sycl::half));
        }
        if (got != lane_bytes_[dev])
            return "request lanes: internal: card " + std::to_string(dev) + " allocated " + std::to_string(got) +
                   " bytes for lane " + std::to_string(lane) + ", the arithmetic says " + std::to_string(lane_bytes_[dev]);
    }
    if (auto m = lane_mtp_alloc(lane); !m.empty()) return m;
    if (lanes_lazy_) std::fprintf(stderr, "[qwen35split] lane %u allocated on its first request\n", lane);
    return {};
}

// the lane's round checkpoints and KV-length snapshots (what init_lane_mtp built for every lane at once before the lanes
// were lazy): idempotent, nothing to do while the rounds are off or the lane has no state yet
std::string Qwen35SplitModel::lane_mtp_alloc(uint32_t lane) {
    if (!lmtp_V_ || lane >= lmtp_.size()) return {};
    LaneMtp& m = lmtp_[lane];
    if (m.ready) return {};
    if (m.ck.size() != n_dev_) m.ck.resize(n_dev_);
    if (m.kvsnap.size() != n_dev_) m.kvsnap.assign(n_dev_, {});
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (lane_dn(lane, dev).ready())
        {
            if (auto e = m.ck[dev].init(fleet_->dev(dev), lane_dn(lane, dev), lane_group_rows()); !e.empty())
                return "MTP rounds: lane " + std::to_string(lane) + " checkpoints on card " + std::to_string(dev) + ": " + e;
            if (long_ck_.size() != n_dev_) long_ck_.resize(n_dev_);
            if (lmtp_V_ > lane_group_rows())   // (sized once: every lane's DeltaNet state has the same shape)
                if (std::lock_guard<std::mutex> lk(long_mu_); !long_off_)
                if (auto e = long_ck_[dev].init(fleet_->dev(dev), lane_dn(lane, dev), lmtp_V_); !e.empty())
                    return "MTP rounds: the long round's checkpoints on card " + std::to_string(dev) + ": " + e;
        }
        if (lane_kv(lane, dev).ready()) m.kvsnap[dev].assign(lane_kv(lane, dev).config().n_layers_full, 0);
    }
    m.ready = true;
    return {};
}

void Qwen35SplitModel::select_lane(uint32_t lane) {
    for (uint32_t dev = 0; dev < n_dev_; ++dev) cur_[dev] = lane;
}

void Qwen35SplitModel::reset_state() {
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (dn_at(dev).ready()) dn_at(dev).reset(fleet_->dev(dev).queue());
        if (kv_at(dev).ready()) kv_at(dev).reset();
    }
}

// forward() / forward_slots' embedding on the embed card: host ids in, n rows into ws_[embed_dev].x
std::string Qwen35SplitModel::embed_rows(const int32_t* ids, uint32_t n) {
    auto& q = fleet_->dev(plan_.embed_dev).queue();
    Workspace& w = ws_[plan_.embed_dev];
    if (!w.ids) return "d_ids alloc failed";
    fleet_->dev(plan_.embed_dev).h2d(w.ids, ids, n * sizeof(int32_t));
    const uint32_t H = cfg_.dense.hidden;
    if (token_embd_dtype_ == DType::kQ4_K)      embedding_lookup_q4k(q, w.ids, token_embd_, w.x, n, H);
    else if (token_embd_dtype_ == DType::kQ8_0) embedding_lookup_q8_0(q, w.ids, token_embd_, w.x, n, H);
    else if (token_embd_dtype_ == DType::kQ5_K) embedding_lookup_q5k(q, w.ids, token_embd_, w.x, n, H);
    else                                        embedding_lookup_q6k(q, w.ids, token_embd_, w.x, n, H);
    return {};
}

// ---- P4 B45: image input (the header's note). ------------------------------------------------------------------------
std::string Qwen35SplitModel::vis_append(VisStage& v, const float* rows_f32, uint32_t t0, uint32_t n_rows) const {
    if (!rows_f32 || !n_rows) return "qwen35split set_vision: empty rows";
    if (uint64_t(t0) + n_rows > max_ctx_) return "qwen35split set_vision: span past max_ctx";
    const uint32_t H = cfg_.dense.hidden;
    const size_t row0 = v.rows.size() / H;
    v.rows.resize(v.rows.size() + size_t(n_rows) * H);
    for (size_t i = 0; i < size_t(n_rows) * H; ++i) v.rows[row0 * H + i] = sycl::half(rows_f32[i]);
    v.spans.push_back({t0, n_rows, uint32_t(row0)});
    return {};
}

std::string Qwen35SplitModel::set_vision(const float* rows_f32, uint32_t t0, uint32_t n_rows) {
    return vis_append(vis_, rows_f32, t0, n_rows);
}

void Qwen35SplitModel::set_mrope(const int32_t* pos3, uint32_t n_total, int32_t delta) {
    vis_.mrope3.assign(pos3, pos3 + size_t(3) * n_total);
    vis_.n = n_total;
    vis_.delta = delta;
}

void Qwen35SplitModel::clear_vision() { vis_ = VisStage{}; }

std::string Qwen35SplitModel::set_lane_vision(uint32_t lane, const float* rows_f32,
                                              std::span<const std::pair<uint32_t, uint32_t>> spans, const int32_t* pos3,
                                              uint32_t n_total, int32_t delta) {
    if (lane >= lane_vis_.size()) return "qwen35split set_lane_vision: no lane " + std::to_string(lane);
    if (!pos3 || !n_total || uint64_t(n_total) > lane_ctx(lane)) return "qwen35split set_lane_vision: bad M-RoPE table";
    VisStage v;
    size_t row = 0;
    for (const auto& [t0, n] : spans) {
        if (uint64_t(t0) + n > n_total) return "qwen35split set_lane_vision: a span past the prompt";
        if (auto e = vis_append(v, rows_f32 + row * cfg_.dense.hidden, t0, n); !e.empty()) return e;
        row += n;
    }
    v.mrope3.assign(pos3, pos3 + size_t(3) * n_total);
    v.n = n_total;
    v.delta = delta;
    lane_vis_[lane] = std::move(v);
    return {};
}

void Qwen35SplitModel::clear_lane_vision(uint32_t lane) {
    if (lane < lane_vis_.size()) lane_vis_[lane] = VisStage{};
}

// The piece [start, start + T)'s positions onto card dev: the linear token positions (every path's KV index and, without
// vision, the rope) and, with v's table, the [3, T] M-RoPE slice the rope reads instead. One blocking copy each, as
// forward() did before B45.
void Qwen35SplitModel::upload_positions(uint32_t dev, uint32_t start, uint32_t T, const VisStage& v) {
    Workspace& w = ws_[dev];
    std::vector<int32_t> pos(T);
    for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(start + t);
    fleet_->dev(dev).h2d(w.positions, pos.data(), T * sizeof(int32_t));
    if (v.n) {
        std::vector<int32_t> p3(size_t(3) * T);
        qwen4_mrope3_slice(v.mrope3.data(), v.n, v.delta, start, T, p3.data());
        fleet_->dev(dev).h2d(w.positions3, p3.data(), p3.size() * sizeof(int32_t));
    }
}

// v's projector rows over the piece's gathered embedding rows (f16 row copies on the embed card's in-order queue: after
// the gather, before layer 0), through the embed card's pinned stage (blocking).
void Qwen35SplitModel::splice_vision(sycl::half* x, uint32_t start, uint32_t T, const VisStage& v) {
    if (v.spans.empty()) return;
    const uint32_t H = cfg_.dense.hidden;
    for (const Qwen4VisSplice& r : qwen4_vis_splice_ranges(v.spans, start, T))
        fleet_->dev(plan_.embed_dev).h2d(x + uint64_t(r.dst) * H, v.rows.data() + uint64_t(r.src) * H,
                                         uint64_t(r.n) * H * sizeof(sycl::half));
}

std::string Qwen35SplitModel::forward_stage(uint32_t dev, uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0,
                                            sycl::half* x_host, bool pk) {
    if (T == 0) return "T == 0";
    if (lane >= n_lanes() || n_dev_ > 2 || dev >= n_dev_ || !lane_logits_) return "forward_stage: no such lane/card (lanes not initialised?)";
    if (vision_active()) return "forward_stage: the --parallel 1 image staging is set while the lanes run";
    if (uint64_t(pos0) + T > lane_ctx(lane))
        return "forward_stage: rows [" + std::to_string(pos0) + ", " + std::to_string(pos0 + T) + ") past lane " +
               std::to_string(lane) + "'s " + std::to_string(lane_ctx(lane)) + " positions";
    if (tp_ && dev != 0) return "forward_stage: tensor parallel runs as one stage (card 0)";
    const uint32_t nd = tp_ ? 2u : 1u;   // the cards this stage drives
    for (uint32_t k = 0; k < nd; ++k) {
        const uint32_t d = tp_ ? k : dev;
        if (auto m = ensure_ws(d, T); !m.empty()) return m;
        cur_[d] = lane;
    }
    auto& q = fleet_->dev(dev).queue();
    Workspace& w = ws_[dev];
    const uint32_t H = cfg_.dense.hidden;
    // the lane's images (set in its serial turn): a prompt piece ropes through the lane's table, a 1-row decode step at
    // position + delta (the rows walk's rope_partial); the KV index stays the token position
    const VisStage* lv = lane_vision_active(lane) ? &lane_vis_[lane] : nullptr;
    const bool rows_walk = T == 1 && !pk;
    if (lv && rows_walk && pos0 < lv->n)
        return "forward_stage: lane " + std::to_string(lane) + " has a 1-row step at " + std::to_string(pos0) +
               ", inside its image prompt (" + std::to_string(lv->n) + " rows)";
    // forward()'s per-card order: positions, the reset at pos 0, the embedding (card 0) or the residual in (card 1), the
    // layers, then the residual out (card 0) or the head on the last row (card 1)
    for (uint32_t k = 0; k < nd; ++k) {
        const uint32_t d = tp_ ? k : dev;
        if (lv && !rows_walk) upload_positions(d, pos0, T, *lv);
        else {
            std::vector<int32_t> pos(T);
            for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(pos0 + t) + (lv ? lv->delta : 0);
            fleet_->dev(d).h2d(ws_[d].positions, pos.data(), T * sizeof(int32_t));
        }
        if (pos0 == 0) {
            if (dn_at(d).ready()) dn_at(d).reset(fleet_->dev(d).queue());
            if (kv_at(d).ready()) kv_at(d).reset();
        }
    }
    const uint64_t xb = uint64_t(T) * H * sizeof(sycl::half);
    if (dev == plan_.embed_dev) {
        if (auto m = embed_rows(ids, T); !m.empty()) return m;
        if (lv) splice_vision(w.x, pos0, T, *lv);
    } else fleet_->dev(dev).h2d(w.x, x_host, xb);
    if (tp_) tp_bcast_x(T);
    const std::function<std::string(uint32_t)> walk = [&](uint32_t d) -> std::string {
        if (!rows_walk) { stage_card_prefill(d, T, pos0, lv != nullptr); return {}; }
        KvCache* kv = &kv_at(d);
        DeltaNetState* dn = &dn_at(d);
        return stage_card_rows(d, 1, &pos0, &kv, &dn);
    };
    if (tp_) { if (auto m = tp_each(walk); !m.empty()) return "tensor parallel: " + m; }
    else if (auto m = walk(dev); !m.empty()) return m;
    if (dev != head_stage()) { fleet_->dev(dev).d2h(x_host, w.x, xb); return {}; }
    // (tensor parallel: both cards hold the summed residual after the last block; the head reads card head_dev's copy)
    const uint32_t hd = plan_.head_dev; Workspace& wh = ws_[hd]; auto& qh = fleet_->dev(hd).queue();
    if (lmtp_V_ && lane < lmtp_.size() && lmtp_[lane].win.kc && ids) {   // 2026-11-29: the draft head's context rows
        LaneMtp& lm = lmtp_[lane];
        if (T > 1) {            // a prompt piece: its newest rows wait for the lane's first draft (lane_win_catch_up)
            const uint32_t n = std::min<uint32_t>(T - 1, LaneMtp::kPfRows), r0 = T - 1 - n;
            qh.memcpy(lm.pf_h, wh.x + uint64_t(r0) * H, uint64_t(n) * H * sizeof(sycl::half));
            lm.pf_tok.assign(ids + r0 + 1, ids + T);
            lm.pf_n = n; lm.pf_pos0 = pos0 + r0;
        } else if (lm.have_h && lm.h_pos + 1 == pos0) {   // a plain step: the row of the position before it
            lane_win_catch_up(lane);
            mtp_.ingest_rows(qh, lm.win, lm.h_last, ids, 1, int64_t(lm.h_pos));
        }
    }
    lane_keep_hidden(lane, T - 1, pos0 + T - 1);   // (2026-10-21: the next MTP round's conditioning; no-op without rounds)
    rms_norm_f32w(qh, wh.x + uint64_t(T - 1) * H, output_norm_, wh.x_normed, 1, H, cfg_.dense.rms_eps);
    sgemv(hd, wh.x_normed, output_, lane_logits_, H, cfg_.dense.vocab, 1).wait();
    return {};
}

std::string Qwen35SplitModel::forward_stage_rows(uint32_t dev, std::span<const uint32_t> lanes, const int32_t* ids,
                                                 const uint32_t* pos0, sycl::half* x_host) {
    const uint32_t G = uint32_t(lanes.size());
    if (G < 2 || G > kMaxRows) return "forward_stage_rows: " + std::to_string(G) + " rows (2.." + std::to_string(kMaxRows) + ")";
    if (n_dev_ > 2 || dev >= n_dev_ || !rows_logits_) return "forward_stage_rows: no such card (lanes not initialised?)";
    for (uint32_t i = 0; i < G; ++i) {
        if (lanes[i] >= n_lanes()) return "forward_stage_rows: no lane " + std::to_string(lanes[i]);
        if (pos0[i] == 0 || pos0[i] >= lane_ctx(lanes[i]))
            return "forward_stage_rows: lane " + std::to_string(lanes[i]) + " at " + std::to_string(pos0[i]) + " (a decode row needs 1.." +
                   std::to_string(lane_ctx(lanes[i]) - 1) + ")";
        for (uint32_t j = 0; j < i; ++j)
            if (lanes[j] == lanes[i]) return "forward_stage_rows: lane " + std::to_string(lanes[i]) + " twice";
    }
    if (tp_ && dev != 0) return "forward_stage_rows: tensor parallel runs as one stage (card 0)";
    const uint32_t nd = tp_ ? 2u : 1u;
    for (uint32_t k = 0; k < nd; ++k)
        if (auto m = ensure_ws(tp_ ? k : dev, G); !m.empty()) return m;
    auto& q = fleet_->dev(dev).queue();
    Workspace& w = ws_[dev];
    const uint32_t H = cfg_.dense.hidden, V = cfg_.dense.vocab;
    // the rope positions: a lane with images decodes at position + delta (forward_stage's 1-row rule); the KV index stays pos0
    int32_t pos[kMaxRows];
    for (uint32_t i = 0; i < G; ++i) {
        pos[i] = int32_t(pos0[i]);
        if (!lane_vision_active(lanes[i])) continue;
        const VisStage& v = lane_vis_[lanes[i]];
        if (pos0[i] < v.n)
            return "forward_stage_rows: lane " + std::to_string(lanes[i]) + " at " + std::to_string(pos0[i]) + ", inside its image prompt";
        pos[i] += v.delta;
    }
    for (uint32_t k = 0; k < nd; ++k) { const uint32_t d = tp_ ? k : dev; fleet_->dev(d).h2d(ws_[d].positions, pos, G * sizeof(int32_t)); }
    const uint64_t xb = uint64_t(G) * H * sizeof(sycl::half);
    if (dev == plan_.embed_dev) { if (auto m = embed_rows(ids, G); !m.empty()) return m; }
    else fleet_->dev(dev).h2d(w.x, x_host, xb);
    if (tp_) tp_bcast_x(G);
    const std::function<std::string(uint32_t)> walk = [&](uint32_t d) -> std::string {
        KvCache* kv[kMaxRows];
        DeltaNetState* dn[kMaxRows];
        for (uint32_t i = 0; i < G; ++i) { kv[i] = &lane_kv(lanes[i], d); dn[i] = &lane_dn(lanes[i], d); }
        return stage_card_rows(d, G, pos0, kv, dn);
    };
    if (tp_) { if (auto m = tp_each(walk); !m.empty()) return "tensor parallel: " + m; }
    else if (auto m = walk(dev); !m.empty()) return m;
    if (dev != head_stage()) { fleet_->dev(dev).d2h(x_host, w.x, xb); return {}; }
    const uint32_t hd = plan_.head_dev; Workspace& wh = ws_[hd]; auto& qh = fleet_->dev(hd).queue();
    for (uint32_t i = 0; i < G; ++i) lane_keep_hidden(lanes[i], i, pos0[i]);   // (2026-10-21: the lanes' MTP rounds)
    // forward_slots' head: the G rows normalised, the batched lm_head
    rms_norm_f32w(qh, wh.x, output_norm_, wh.x_normed, G, H, cfg_.dense.rms_eps);
    sgemv_rows(hd, wh.x_normed, output_, rows_logits_, H, V, G).wait();
    return {};
}

// ===========================================================================
// 2026-10-21: MTP draft rounds on the request lanes (the header's note).
// ===========================================================================
void Qwen35SplitModel::lane_keep_hidden(uint32_t lane, uint32_t row, uint32_t pos) {
    if (!lmtp_V_ || lane >= lmtp_.size()) return;
    LaneMtp& m = lmtp_[lane];
    const uint32_t H = cfg_.dense.hidden;
    fleet_->dev(plan_.head_dev).queue().memcpy(m.h_last, ws_[plan_.head_dev].x + uint64_t(row) * H, uint64_t(H) * sizeof(sycl::half));
    m.have_h = true;
    m.h_pos = pos;
    long_round_done(lane);   // (a prompt piece or a plain step: no round of this lane is in flight)
}

uint64_t Qwen35SplitModel::long_rounds_bytes() const {
    std::lock_guard<std::mutex> lk(long_mu_);
    uint64_t mx = 0;
    for (const auto& c : long_ck_)
        if (c.ckpt_state) mx = std::max<uint64_t>(mx, uint64_t(c.K) * c.n_lin * (c.state_elems * sizeof(float) + c.conv_elems * sizeof(sycl::half)));
    return mx;
}

bool Qwen35SplitModel::drop_long_rounds() {
    std::lock_guard<std::mutex> lk(long_mu_);
    long_off_ = true;
    if (long_busy_) return false;
    bool any = false;
    for (uint32_t d = 0; d < long_ck_.size(); ++d) {
        if (!long_ck_[d].ckpt_state) continue;
        fleet_->dev(d).queue().wait();   // (a kept round's copies out of it may still be queued)
        long_ck_[d].free_storage(); any = true;
    }
    if (any) std::fprintf(stderr, "[qwen35split] the long rounds' checkpoints are given back for a new lane (rounds of %u rows from here)\n", lane_group_rows());
    return any;
}

void Qwen35SplitModel::long_round_done(uint32_t lane) {
    std::lock_guard<std::mutex> lk(long_mu_);
    if (long_busy_ != lane + 1) return;
    long_busy_ = 0;
    if (long_off_)
        for (uint32_t d = 0; d < long_ck_.size(); ++d) {
            if (!long_ck_[d].ckpt_state) continue;
            fleet_->dev(d).queue().wait();
            long_ck_[d].free_storage();
        }
}

void Qwen35SplitModel::lane_win_catch_up(uint32_t lane) {
    LaneMtp& m = lmtp_[lane];
    if (!m.pf_n || !m.win.kc) return;
    mtp_.ingest_rows(fleet_->dev(plan_.head_dev).queue(), m.win, m.pf_h, m.pf_tok.data(), m.pf_n, int64_t(m.pf_pos0));
    m.pf_n = 0;
}

uint64_t Qwen35SplitModel::lane_mtp_bytes(uint32_t dev) const {
    if (dev >= lmtp_bytes_.size() || lmtp_.empty()) return 0;
    return lmtp_bytes_[dev] / lmtp_.size();
}

std::string Qwen35SplitModel::init_lane_mtp(uint32_t V) {
    if (!mtp_.loaded) return "the MTP head is not loaded (--spec)";
    if (lane_kv_.empty() || !lane_logits_) return "the request lanes are not initialised";
    V = std::min<uint32_t>(16u, std::max<uint32_t>(2u, V));
    if (lmtp_V_) return lmtp_V_ == V ? std::string() : "MTP rounds already initialised for " + std::to_string(lmtp_V_) + " rows";
    const uint32_t n = n_lanes(), H = cfg_.dense.hidden, vocab = cfg_.dense.vocab, hd = plan_.head_dev;
    // what it takes, card by card, against what the card has free (no allocation before the check)
    std::vector<uint64_t> need(n_dev_, 0);
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        if (dn_[dev].ready()) {
            const auto& d = dn_[dev];
            const uint32_t gv = lmtp_group_V_ >= 2 ? std::min(lmtp_group_V_, V) : V;   // (+ the one long set, spread over the lanes)
            need[dev] += (uint64_t(n) * gv + (V > gv ? V : 0)) * d.config().n_layers_linear *

                         (d.state_elems_per_layer() * sizeof(float) + d.conv_elems_per_layer() * sizeof(sycl::half));
        }
        if (dev == hd) need[dev] += uint64_t(n) * (uint64_t(V) * (vocab + H) + H) * sizeof(sycl::half);
        const sycl::device dv = fleet_->dev(dev).device();
        if (dv.has(sycl::aspect::ext_intel_free_memory)) {
            const uint64_t free_now = dv.get_info<sycl::ext::intel::info::device::free_memory>();
            constexpr uint64_t kKeep = 512ull << 20;   // the runtime's own growth (the lanes' reserve is the load's)
            if (need[dev] + kKeep > free_now)
                return "MTP rounds for " + std::to_string(n) + " lanes need " + std::to_string(need[dev] >> 20) + " MiB on card " +
                       std::to_string(dev) + ", " + std::to_string(free_now >> 20) + " MiB free (keeping 512)";
        }
    }
    lmtp_.clear();
    lmtp_.resize(n);   // (never resized again: the checkpoints free their own storage)
    lmtp_V_ = V;       // (lane_mtp_alloc reads it; a lazy lane builds its checkpoints when it fills)
    auto& ha = fleet_->dev(hd);
    for (uint32_t lane = 0; lane < n; ++lane) {
        LaneMtp& m = lmtp_[lane];
        m.ck.resize(n_dev_);
        m.kvsnap.assign(n_dev_, {});
        if (lane_ready(lane))
            if (auto e = lane_mtp_alloc(lane); !e.empty()) { lmtp_.clear(); lmtp_V_ = 0; return e; }
        m.d_all  = static_cast<sycl::half*>(ha.malloc(uint64_t(V) * vocab * sizeof(sycl::half)));
        m.d_hid  = static_cast<sycl::half*>(ha.malloc(uint64_t(V) * H * sizeof(sycl::half)));
        m.h_last = static_cast<sycl::half*>(ha.malloc(uint64_t(H) * sizeof(sycl::half)));
        if (mtp_.win_alloc(m.win)) {   // (owned by the head; without it the lane drafts on the burst-private cache)
            m.pf_h = static_cast<sycl::half*>(ha.malloc(uint64_t(LaneMtp::kPfRows) * H * sizeof(sycl::half)));
            if (m.pf_h) owned_[plan_.head_dev].push_back(m.pf_h); else m.win.kc = m.win.vc = nullptr;
        }
        for (void* p : {static_cast<void*>(m.d_all), static_cast<void*>(m.d_hid), static_cast<void*>(m.h_last)})
            if (p) owned_[hd].push_back(p);
        if (!m.d_all || !m.d_hid || !m.h_last) { lmtp_.clear(); lmtp_V_ = 0; return "MTP rounds: lane " + std::to_string(lane) + " buffers alloc failed"; }
    }
    for (uint32_t dev = 0; dev < n_dev_; ++dev)   // (a lane's bytes: without the one long set)
        if (dn_[dev].ready() && V > lane_group_rows())
            need[dev] -= uint64_t(V) * dn_[dev].config().n_layers_linear *
                         (dn_[dev].state_elems_per_layer() * sizeof(float) + dn_[dev].conv_elems_per_layer() * sizeof(sycl::half));
    lmtp_bytes_ = need;
    return {};
}

// Expected tokens = the unconditional input + cumulative draft-prefix reach probabilities.
// Lane cost proxy (ms/round): fixed cost + ms per total verify row, not measured on the hot path.
uint32_t Qwen35SplitModel::RoundPolicy::rows(uint32_t max_rows) const {
    uint32_t chosen = 2;
    double best = 0, tokens = 1, reach = 1;
    for (uint32_t r = 2; r <= max_rows; ++r) {
        reach *= double(acc[r - 2]); tokens += reach;
        const double rate = tokens / (32.0 + 4.2 * double(r));
        if (rate > best) { best = rate; chosen = r; }
    }
    return chosen;
}

void Qwen35SplitModel::RoundPolicy::observe(uint32_t draft_index, bool matched) {
    float& p = acc[draft_index];
    p = 0.92f * p + 0.08f * (matched ? 1.f : 0.f);
}

std::string Qwen35SplitModel::lane_draft(uint32_t lane, int32_t next, uint32_t pos, const SpecDraftSampling& ds,
                                         std::vector<int32_t>& out) {
    out.clear();
    if (!lmtp_V_ || lane >= lmtp_.size()) return "lane_draft: no MTP rounds on the lanes";
    LaneMtp& m = lmtp_[lane];
    if (!m.have_h || m.h_pos + 1 != pos) return {};
    auto& qh = fleet_->dev(plan_.head_dev).queue();
    std::vector<int32_t> d;
    // 2026-11-21: the lanes judge a draft one-hot (kept while the model's own sample equals it, lanes_serve draft_landed),
    // so a SAMPLED draft is kept with probability sum_x p(x) q(x) -- two independent draws must coincide -- while the
    // draft head's top token is kept with p(top). Both are exact (the reply is always the model's own sample).
    // IE_QWEN35_DRAFT_SAMPLED=1 = the sampled drafts as before; default: the top token at every temperature.
    static const bool sampled = [] { const char* v = std::getenv("IE_QWEN35_DRAFT_SAMPLED"); return v && *v == '1'; }();
    lane_win_catch_up(lane);
    MtpHead::Win* w = m.win.kc ? &m.win : nullptr;
    // the round's rows: the count with the most expected tokens per millisecond (the header's note). (The head used to
    // make lmtp_V_ drafts and the round used lmtp_V_ - 1: one draft step, ~1.9 ms, for nothing.)
    static const bool adapt = [] { const char* v = std::getenv("IE_QWEN35_ROUND_ADAPT"); return !(v && *v == '0'); }();
    long_round_done(lane);
    uint32_t Vmax = lane_group_rows();
    bool long_ok = false;
    if (lmtp_alone_ && lmtp_V_ > Vmax) {
        std::lock_guard<std::mutex> lk(long_mu_);
        long_ok = !long_off_ && !long_busy_ && long_ck_.size() == n_dev_;
        for (uint32_t dv = 0; dv < n_dev_ && long_ok; ++dv) if (lane_dn(lane, dv).ready() && !long_ck_[dv].ckpt_state) long_ok = false;
        if (long_ok) { Vmax = lmtp_V_; long_busy_ = lane + 1; }   // (released below when the round is short after all)
    }
    uint32_t R = Vmax;
    if (adapt && lmtp_alone_ && Vmax > 2) R = m.policy.rows(Vmax);
    const uint32_t Kd = R - 1;
    if (long_ok && R <= lane_group_rows()) long_round_done(lane);
    if (ds.temperature > 0.f && sampled)
        mtp_.draft_device_sampled(qh, m.h_last, next, /*p_base=*/0, Kd, d, ds.temperature, ds.top_k, ds.top_p, ds.min_p, ds.seed, w, int64_t(m.h_pos));
    else
        mtp_.draft_device_argmax(qh, m.h_last, next, /*p_base=*/0, Kd, d, w, int64_t(m.h_pos));
    if (d.size() < Kd) return "lane_draft: the draft head gave " + std::to_string(d.size()) + " tokens";
    out.assign(d.begin(), d.begin() + Kd);
    m.round_tok.assign(1, next); m.round_tok.insert(m.round_tok.end(), out.begin(), out.end());
    return {};
}

bool Qwen35SplitModel::lane_draft_rows(std::span<const uint32_t> lanes, const int32_t* next, const uint32_t* pos,
                                       std::vector<std::vector<int32_t>>& outs) {
    outs.assign(lanes.size(), {});
    static const bool sampled = [] { const char* v = std::getenv("IE_QWEN35_DRAFT_SAMPLED"); return v && *v == '1'; }();
    static const bool off = [] { const char* v = std::getenv("IE_QWEN35_DRAFT_ROWS"); return v && *v == '0'; }();
    if (!lmtp_V_ || lmtp_V_ < 2 || sampled || off) return false;
    const sycl::half* hl[MtpHead::kRowsMax]; int32_t tn[MtpHead::kRowsMax]; uint32_t at[MtpHead::kRowsMax], G = 0;
    MtpHead::Win* wn[MtpHead::kRowsMax]; int64_t ap[MtpHead::kRowsMax];
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (lanes[i] >= lmtp_.size()) return false;
        LaneMtp& m = lmtp_[lanes[i]];
        if (!m.have_h || m.h_pos + 1 != pos[i]) continue;   // no hidden for pos - 1: this lane takes a plain step
        if (G == MtpHead::kRowsMax) return false;
        hl[G] = m.h_last; tn[G] = next[i]; at[G] = uint32_t(i); wn[G] = &m.win; ap[G] = int64_t(m.h_pos); ++G;
    }
    if (G < 2) return false;
    for (uint32_t g = 0; g < G; ++g) lane_win_catch_up(lanes[at[g]]);
    std::vector<std::vector<int32_t>> d;
    const uint32_t gV = lmtp_group_V_ >= 2 ? std::min(lmtp_group_V_, lmtp_V_) : lmtp_V_;
    if (!mtp_.draft_rows_argmax(fleet_->dev(plan_.head_dev).queue(), G, hl, tn, gV - 1, d, wn, ap)) return false;
    for (uint32_t g = 0; g < G; ++g) {
        LaneMtp& m = lmtp_[lanes[at[g]]];
        m.round_tok.assign(1, tn[g]); m.round_tok.insert(m.round_tok.end(), d[g].begin(), d[g].end());
        outs[at[g]] = std::move(d[g]);
    }
    return true;
}

std::string Qwen35SplitModel::forward_stage_verify(uint32_t dev, uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0,
                                                   sycl::half* x_host) {
    if (!lmtp_V_ || lane >= lmtp_.size()) return "forward_stage_verify: no MTP rounds on the lanes (init_lane_mtp)";
    if (T < 2 || T > lmtp_V_) return "forward_stage_verify: " + std::to_string(T) + " rows (2.." + std::to_string(lmtp_V_) + ")";
    if (n_dev_ > 2 || dev >= n_dev_) return "forward_stage_verify: no card " + std::to_string(dev);
    if (vision_active()) return "forward_stage_verify: the --parallel 1 image staging is set while the lanes run";
    if (pos0 == 0 || uint64_t(pos0) + T > lane_ctx(lane))
        return "forward_stage_verify: rows [" + std::to_string(pos0) + ", " + std::to_string(pos0 + T) + ") on lane " +
               std::to_string(lane) + " (1.." + std::to_string(lane_ctx(lane)) + ")";
    if (tp_ && dev != 0) return "forward_stage_verify: tensor parallel runs as one stage (card 0)";
    const uint32_t nd = tp_ ? 2u : 1u;
    for (uint32_t k = 0; k < nd; ++k) {
        const uint32_t d = tp_ ? k : dev;
        if (auto m = ensure_ws(d, T); !m.empty()) return m;   // (init_lanes sized it for kMaxRows: never grows here)
        cur_[d] = lane;
    }
    auto& q = fleet_->dev(dev).queue();
    Workspace& w = ws_[dev];
    const uint32_t H = cfg_.dense.hidden;
    // a decode row of a lane with images ropes at position + delta through rope_partial (forward_stage's 1-row rule)
    const VisStage* lv = lane_vision_active(lane) ? &lane_vis_[lane] : nullptr;
    if (lv && pos0 < lv->n)
        return "forward_stage_verify: lane " + std::to_string(lane) + " at " + std::to_string(pos0) + ", inside its image prompt";
    int32_t pos[16];
    for (uint32_t t = 0; t < T; ++t) pos[t] = int32_t(pos0 + t) + (lv ? lv->delta : 0);
    for (uint32_t k = 0; k < nd; ++k) { const uint32_t d = tp_ ? k : dev; fleet_->dev(d).h2d(ws_[d].positions, pos, T * sizeof(int32_t)); }
    const uint64_t xb = uint64_t(T) * H * sizeof(sycl::half);
    if (dev == plan_.embed_dev) { if (auto m = embed_rows(ids, T); !m.empty()) return m; }
    else fleet_->dev(dev).h2d(w.x, x_host, xb);
    if (tp_) tp_bcast_x(T);
    LaneMtp& m = lmtp_[lane];
    if (dev == 0 || tp_) m.long_round = T > lane_group_rows();   // (set at the round's first stage)
    const std::function<std::string(uint32_t)> walk = [&](uint32_t d) -> std::string {
        KvCache& kv = lane_kv(lane, d);
        DeltaNetState& dn = lane_dn(lane, d);
        for (uint32_t l = 0; l < uint32_t(m.kvsnap[d].size()); ++l) m.kvsnap[d][l] = kv.length(l);
        LaneVerifyScope verify_scope;   // sgemv's verify route on this card's thread only (each tensor-parallel thread sets its own)
        const bool rows_attn = kv.ready() && d < rows_partials_.size() && rows_partials_[d];
        card_layers(d, T, pos0, kv, dn, dn.ready() ? (m.long_round ? &long_ck_[d] : &m.ck[d]) : nullptr, /*verify=*/true, /*mrope=*/false,
                    rows_attn ? rows_partials_[d] : nullptr, rows_attn ? rows_table_[d] : nullptr, rows_partials_floats_, nullptr);
        return {};
    };
    if (tp_) { if (auto e = tp_each(walk); !e.empty()) return "tensor parallel: " + e; }
    else if (auto e = walk(dev); !e.empty()) return e;
    if (dev != head_stage()) { fleet_->dev(dev).d2h(x_host, w.x, xb); return {}; }
    const uint32_t hd = plan_.head_dev; Workspace& wh = ws_[hd]; auto& qh = fleet_->dev(hd).queue();
    // forward()'s spec head: the rows' final residual (the next round's conditioning), then lm_head over every row
    qh.memcpy(m.d_hid, wh.x, xb);
    rms_norm_f32w(qh, wh.x, output_norm_, wh.x_normed, T, H, cfg_.dense.rms_eps);
    // 2026-11-28: the head is a verify product too. The scope above ends with the walk, so the round's head (T rows over
    // the whole vocabulary) took the prefill route: a K-quant head was expanded to F16 every round (~20 ms of a 54 ms
    // round; the lanes' drafts gained nothing on Q6_K / Q5_K / Q4_K files), a Q8_0 head went through the matmul.
    LaneVerifyScope head_scope;
    sgemv(hd, wh.x_normed, output_, m.d_all, H, cfg_.dense.vocab, T).wait();
    m.base = pos0; m.rows = T;
    m.have_h = false;   // (until lane_round_keep says which row is the lane's)
    return {};
}


// ===========================================================================
// 2026-11-28: several lanes' draft rounds in one step (the header's note). card_layers' verify walk with the rows of G
// lanes side by side: the stateless launches (norms, every weight product, the element-wise ops) run once over all R
// rows; the stateful ones run per lane on its T[g] rows at off[g] with the lane's own state.
// ===========================================================================
void Qwen35SplitModel::card_layers_rounds(uint32_t dev, uint32_t G, const uint32_t* T, const uint32_t* off, const uint32_t* pos0,
                                          KvCache* const* kv, DeltaNetState* const* dn, Qwen35SpecCheckpoint* const* ck) {
    const Qwen35Config& C = wcfg();
    const DenseConfig& dc = C.dense;
    const uint32_t H = dc.hidden, HD = dc.head_dim, N_q = dc.n_q_heads * HD, N_qg = N_q * 2u, N_kv = dc.n_kv_heads * HD,
                   F = dc.ffn, rope_n = dc.rope_dim, n_layers = C.n_transformer_layers(), nkv = dc.n_kv_heads;
    const float eps = dc.rms_eps;
    Workspace& w = ws_[dev];
    auto& q = fleet_->dev(dev).queue();
    const uint32_t R = off[G - 1] + T[G - 1];
    static const bool dec_vec = [] { const char* e = std::getenv("IE_Q35_FA2_VEC"); return !e || std::atoi(e) != 0; }();
    // each lane's rows-attention plan (forward_stage_verify's, on the lane's own table and partials slice)
    FaDecodeRowsPlan plan[kMaxRows];
    bool planned[kMaxRows] = {};
    float* vpart = dev < rows_partials_.size() ? rows_partials_[dev] : nullptr;
    static const bool group_opt = [] {
        const char* e = std::getenv("IE_Q27_TP_GROUP_ATTN");
        return e && !std::strcmp(e, "1");
    }();
    bool packed = group_opt && tp_ && G >= 2 && R <= kFaDecodeRowsMax && dc.n_q_heads == 12 && nkv == 2 && HD == 256;
    FaDecodeRow all[kMaxRows];
    uint32_t ends[kMaxRows];
    for (uint32_t g = 0; g < G; ++g) {
        if (!(vpart && spec_rows_on() && T[g] >= 2 && T[g] <= kFaDecodeRowsMax && kv[g]->ready() && w.attn_partials &&
              dev < round_tables_.size() && g < round_tables_[dev].size() && round_tables_[dev][g])) { packed = false; continue; }
        planned[g] = true;
        packed = packed && kv[g]->config().n_layers_full == kv[0]->config().n_layers_full && !kv[g]->is_int8() && kv[g]->config().n_kv_heads == nkv && kv[g]->config().head_dim == HD;
        const uint32_t max_ctx = kv[g]->config().max_ctx;
        FaDecodeRow* rows = all + off[g];
        for (uint32_t i = 0; i < T[g]; ++i) {
            ends[off[g] + i] = pos0[g] + T[g];
            rows[i].k_base = kv[g]->k_ptr();
            rows[i].v_base = kv[g]->v_ptr();
            rows[i].layer_stride = uint64_t(nkv) * max_ctx * HD;
            rows[i].start_pos = pos0[g] + i;
            rows[i].max_ctx = max_ctx;
            rows[i].kind = q35::xmx_decode(pos0[g] + i, max_ctx) ? FaDecodeKind::kXmx : dec_vec ? FaDecodeKind::kVec : FaDecodeKind::kAuto;
        }
    }
    // Reuse table zero: either the packed plan or the per-lane plans survive for this walk, never both.
    if (packed) packed = fa2_decode_rows_plan(q, all, R, dc.n_q_heads, nkv, HD, rows_partials_floats_,
                                              round_tables_[dev][0], plan[0], ends, kv[0]->config().n_layers_full);
    if (!packed) for (uint32_t g = 0; g < G; ++g) {
        if (planned[g]) planned[g] = fa2_decode_rows_plan(q, all + off[g], T[g], dc.n_q_heads, nkv, HD, rows_partials_floats_,
                                                          round_tables_[dev][g], plan[g]);
    }

    for (uint32_t L = 0; L < n_layers; ++L) {
        if (!on_dev(L, dev)) continue;
        const LayerW& w_l = lay(dev, L);
        rms_norm_f32w(q, w.x, w_l.attn_norm, w.x_normed, R, H, eps);
        if (w_l.is_linear) {
            const uint32_t SKH = C.ssm_n_k_heads, SVH = C.ssm_n_v_heads, SHD = C.ssm_state, SI = C.ssm_inner;
            const uint32_t conv_ch = SI + 2u * SKH * SHD, kw = SKH * SHD, rep = SVH / SKH;
            const float qscale = 1.0f / sycl::sqrt(float(SHD));
            sgemv(dev, w.x_normed, w_l.attn_qkv, w.dn_qkv, H, conv_ch, R);
            for (uint32_t g = 0; g < G; ++g) {   // the lane's conv over its rows, its per-row conv states into its checkpoint
                sycl::half* conv_state = dn[g]->conv_state_ptr() + uint64_t(dn_local_[L]) * dn[g]->conv_elems_per_layer();
                const sycl::half* xin = w.dn_qkv + uint64_t(off[g]) * conv_ch;
                if (ck[g]) {
                    const Qwen35SpecCheckpoint& c = *ck[g];
                    const uint64_t ce = dn[g]->conv_elems_per_layer();
                    const uint32_t km1 = C.ssm_conv_kernel - 1, ch = conv_ch, Tg = T[g];
                    const sycl::half* pst = conv_state;
                    sycl::half* ck_base = c.ckpt_conv + uint64_t(dn_local_[L]) * ce;
                    const uint64_t ck_step = uint64_t(c.n_lin) * ce;
                    q.submit([&](sycl::handler& h) {
                        h.parallel_for(sycl::range<3>(Tg, km1, ch), [=](sycl::id<3> id) {
                            const uint32_t s = uint32_t(id[0]), p = uint32_t(id[1]), cc = uint32_t(id[2]);
                            const int32_t i = int32_t(s) - int32_t(km1 - 1) + int32_t(p);
                            const sycl::half v = (i >= 0) ? xin[uint64_t(i) * ch + cc] : pst[uint64_t(uint32_t(i + int32_t(km1))) * ch + cc];
                            ck_base[uint64_t(s) * ck_step + uint64_t(p) * ch + cc] = v;
                        });
                    });
                }
                depthwise_conv1d_causal(q, xin, w_l.ssm_conv1d_fp16, conv_state, w.dn_conv + uint64_t(off[g]) * conv_ch, T[g], conv_ch,
                                        C.ssm_conv_kernel);
            }
            cast_qkv_split_fp16_to_fp32(q, w.dn_conv, w.dn_qpre, w.dn_kpre, w.dn_vpre, R, kw, SI);
            l2_norm_scale(q, w.dn_qpre, w.dn_qpre, R * SKH, SHD, qscale, 1e-6f);
            l2_norm_scale(q, w.dn_kpre, w.dn_kpre, R * SKH, SHD, 1.0f, 1e-6f);
            repeat_interleave_heads(q, w.dn_qpre, w.dn_qrep, R, SKH, SHD, rep);
            repeat_interleave_heads(q, w.dn_kpre, w.dn_krep, R, SKH, SHD, rep);
            const uint32_t SVHp = ((SVH + 63u) / 64u) * 64u;
            if (w_l.ssm_alpha.dt == DType::kF16 && w_l.ssm_beta.dt == DType::kF16)
                gemv_fp16_rows_dual(q, w.x_normed, H, static_cast<const sycl::half*>(w_l.ssm_alpha.p), w.dn_alpha64,
                                    static_cast<const sycl::half*>(w_l.ssm_beta.p), w.dn_beta64, SVHp, H, SVHp, R);
            else
                for (uint32_t t = 0; t < R; ++t) {
                    dense::gemv_q_T(q, w.x_normed + uint64_t(t) * H, w_l.ssm_alpha, w.dn_alpha64 + uint64_t(t) * SVHp, H, SVHp, 1);
                    dense::gemv_q_T(q, w.x_normed + uint64_t(t) * H, w_l.ssm_beta,  w.dn_beta64  + uint64_t(t) * SVHp, H, SVHp, 1);
                }
            extract_cols(q, w.dn_alpha64, w.dn_alpha_h, R, SVH, SVHp);
            extract_cols(q, w.dn_beta64,  w.dn_beta_h,  R, SVH, SVHp);
            compute_g_beta_h16(q, w.dn_alpha_h, w.dn_beta_h, w_l.ssm_a, w_l.ssm_dt_bias, w.dn_g, w.dn_beta, R, SVH);
            for (uint32_t g = 0; g < G; ++g) {   // the lane's scan over its rows, its per-row states into its checkpoint
                float* state_layer = dn[g]->state_ptr() + uint64_t(dn_local_[L]) * dn[g]->state_elems_per_layer();
                const uint64_t o = off[g];
                const float* qr = w.dn_qrep + o * SVH * SHD; const float* kr = w.dn_krep + o * SVH * SHD;
                const float* vp = w.dn_vpre + o * SI; const float* gg = w.dn_g + o * SVH; const float* bb = w.dn_beta + o * SVH;
                float* out = w.dn_out + o * SVH * SHD;
                if (ck[g]) {
                    const uint64_t se = dn[g]->state_elems_per_layer();
                    deltanet_recurrence_ckpt(q, qr, kr, vp, gg, bb, state_layer, out, ck[g]->ckpt_state + uint64_t(dn_local_[L]) * se,
                                             uint64_t(ck[g]->n_lin) * se, T[g], SVH, SHD, SHD);
                } else
                    deltanet_recurrence(q, qr, kr, vp, gg, bb, state_layer, out, /*B=*/1, T[g], SVH, SHD, SHD);
            }
            sgemv(dev, w.x_normed, w_l.attn_gate, w.dn_z, H, SI, R);
            gated_rms_norm(q, w.dn_out, w.dn_z, w_l.ssm_norm_fp16, w.dn_qkv, R * SVH, SHD, eps);
            sgemv(dev, w.dn_qkv, w_l.ssm_out, w.attn_block, SI, H, R);
        } else {
            sgemv(dev, w.x_normed, w_l.attn_q, w.qg, H, N_qg, R);
            split_q_gate_per_head(q, w.qg, w.q, w.gate, R, dc.n_q_heads, HD);
            sgemv(dev, w.x_normed, w_l.attn_k, w.k, H, N_kv, R);
            sgemv(dev, w.x_normed, w_l.attn_v, w.v, H, N_kv, R);
            rms_norm_f32w(q, w.q, w_l.attn_q_norm, w.q, R * dc.n_q_heads, HD, eps);
            rms_norm_f32w(q, w.k, w_l.attn_k_norm, w.k, R * dc.n_kv_heads, HD, eps);
            rope_partial(q, w.q, w.positions, w.q, R, dc.n_q_heads, HD, rope_n, dc.rope_theta);
            rope_partial(q, w.k, w.positions, w.k, R, dc.n_kv_heads, HD, rope_n, dc.rope_theta);
            const uint32_t li = kv_local_[L];
            if (packed) {
                full_attention_fa2_decode_rows(q, plan[0], w.q, w.k, w.v, w.attn_out, vpart, li);
                for (uint32_t g = 0; g < G; ++g) kv[g]->set_length(li, pos0[g] + T[g]);
            } else for (uint32_t g = 0; g < G; ++g) {
                KvCache& kvc = *kv[g];
                const uint32_t max_ctx = kvc.config().max_ctx, Tg = T[g], sp = pos0[g];
                const uint64_t per_layer_kv = uint64_t(nkv) * max_ctx * HD;
                sycl::half* kc = kvc.k_ptr() + per_layer_kv * li;
                sycl::half* vc = kvc.v_ptr() + per_layer_kv * li;
                const sycl::half* q_in = w.q + uint64_t(off[g]) * N_q;
                const sycl::half* k_in = w.k + uint64_t(off[g]) * N_kv;
                const sycl::half* v_in = w.v + uint64_t(off[g]) * N_kv;
                sycl::half* y = w.attn_out + uint64_t(off[g]) * N_q;
                if (planned[g]) {
                    ie::ps(q, "q27_verify_rows_append", [&](sycl::handler& h) {
                        h.parallel_for(sycl::range<1>(uint64_t(Tg) * nkv * HD), [=](sycl::id<1> id) {
                            const uint64_t idx = id[0];
                            const uint32_t d = uint32_t(idx % HD), kvh = uint32_t((idx / HD) % nkv), t = uint32_t(idx / (uint64_t(nkv) * HD));
                            const uint64_t o = (uint64_t(kvh) * max_ctx + (sp + t)) * HD + d;
                            kc[o] = k_in[idx];
                            vc[o] = v_in[idx];
                        });
                    });
                    full_attention_fa2_decode_rows_shared(q, plan[g], q_in, k_in, v_in, y, vpart + uint64_t(off[g]) * rows_partials_floats_,
                                                          li, sp + Tg);
                } else
                    for (uint32_t t = 0; t < Tg; ++t) {
                        if (q35::xmx_decode(sp + t, max_ctx))
                            full_attention_fa2_decode_xmx(q, q_in + uint64_t(t) * N_q, k_in + uint64_t(t) * N_kv, v_in + uint64_t(t) * N_kv, kc, vc,
                                                          y + uint64_t(t) * N_q, w.attn_partials, sp + t, dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                        else if (dec_vec)
                            full_attention_fa2_decode_vec(q, q_in + uint64_t(t) * N_q, k_in + uint64_t(t) * N_kv, v_in + uint64_t(t) * N_kv, kc, vc,
                                                          y + uint64_t(t) * N_q, w.attn_partials, sp + t, dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                        else
                            full_attention_fa2_decode(q, q_in + uint64_t(t) * N_q, k_in + uint64_t(t) * N_kv, v_in + uint64_t(t) * N_kv, kc, vc,
                                                      y + uint64_t(t) * N_q, w.attn_partials, sp + t, dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
                    }
                if (kvc.is_int8()) kvc.quantize_to_int8(q, li, sp, Tg);
                kvc.set_length(li, sp + Tg);
            }
            sigmoid_gate(q, w.attn_out, w.gate, w.attn_out, uint64_t(R) * N_q);
            sgemv(dev, w.attn_out, w_l.attn_output, w.attn_block, N_q, H, R);
        }
        tp_ar(dev, w.attn_block, uint64_t(R) * H);
        residual_add_rms_norm_fused(q, w.x, w.attn_block, w_l.post_attn_norm, w.x_normed, R, H, eps);
        sgemv(dev, w.x_normed, w_l.ffn_gate, w.ffn_gate, H, F, R);
        sgemv(dev, w.x_normed, w_l.ffn_up,   w.ffn_up,   H, F, R);
        swiglu(q, w.ffn_gate, w.ffn_up, w.ffn_h, uint64_t(R) * F);
        sgemv(dev, w.ffn_h, w_l.ffn_down, w.attn_block, F, H, R);
        tp_ar(dev, w.attn_block, uint64_t(R) * H);
        residual_add(q, w.x, w.attn_block, w.x, uint64_t(R) * H);
    }
}

std::string Qwen35SplitModel::forward_stage_verify_rows(uint32_t dev, std::span<const uint32_t> lanes, const int32_t* ids,
                                                        const uint32_t* T, const uint32_t* pos0) {
    const uint32_t G = uint32_t(lanes.size());
    if (!lmtp_V_) return "forward_stage_verify_rows: no MTP rounds on the lanes (init_lane_mtp)";
    if (n_stages() != 1 || dev != 0) return "forward_stage_verify_rows: rounds share a step on one stage only";
    if (G < 2 || G > kMaxRows || !rows_logits_) return "forward_stage_verify_rows: " + std::to_string(G) + " lanes";
    if (vision_active()) return "forward_stage_verify_rows: the --parallel 1 image staging is set while the lanes run";
    uint32_t off[kMaxRows], R = 0;
    int32_t pos[kMaxRows];
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t lane = lanes[g];
        if (lane >= lmtp_.size() || lane >= n_lanes()) return "forward_stage_verify_rows: no lane " + std::to_string(lane);
        for (uint32_t j = 0; j < g; ++j) if (lanes[j] == lane) return "forward_stage_verify_rows: lane " + std::to_string(lane) + " twice";
        if (T[g] < 2 || T[g] > lmtp_V_) return "forward_stage_verify_rows: " + std::to_string(T[g]) + " rows on lane " + std::to_string(lane);
        if (pos0[g] == 0 || uint64_t(pos0[g]) + T[g] > lane_ctx(lane))
            return "forward_stage_verify_rows: rows [" + std::to_string(pos0[g]) + ", " + std::to_string(pos0[g] + T[g]) + ") on lane " +
                   std::to_string(lane);
        if (R + T[g] > kMaxRows) return "forward_stage_verify_rows: more than " + std::to_string(kMaxRows) + " rows";
        const VisStage* lv = lane_vision_active(lane) ? &lane_vis_[lane] : nullptr;
        if (lv && pos0[g] < lv->n) return "forward_stage_verify_rows: lane " + std::to_string(lane) + " is inside its image prompt";
        off[g] = R;
        for (uint32_t t = 0; t < T[g]; ++t) pos[R + t] = int32_t(pos0[g] + t) + (lv ? lv->delta : 0);
        R += T[g];
    }
    const uint32_t nd = tp_ ? 2u : 1u;
    if (round_tables_.size() != n_dev_) round_tables_.assign(n_dev_, {});
    for (uint32_t d = 0; d < nd; ++d) {
        if (auto m = ensure_ws(d, R); !m.empty()) return m;
        while (round_tables_[d].size() < G) {   // (a group's lane slots, allocated at the first group that large)
            void* t = fleet_->dev(d).malloc(kFaDecodeRowsTableBytes);
            if (!t) return "forward_stage_verify_rows: plan table alloc failed on card " + std::to_string(d);
            owned_[d].push_back(t);
            round_tables_[d].push_back(t);
        }
        fleet_->dev(d).h2d(ws_[d].positions, pos, R * sizeof(int32_t));
    }
    const uint32_t H = cfg_.dense.hidden, V = cfg_.dense.vocab;
    if (auto m = embed_rows(ids, R); !m.empty()) return m;
    if (tp_) tp_bcast_x(R);
    // This is per lane, not per card. Publish once before the TP workers read it.
    for (uint32_t g = 0; g < G; ++g) lmtp_[lanes[g]].long_round = T[g] > lane_group_rows();
    const std::function<std::string(uint32_t)> walk = [&](uint32_t d) -> std::string {
        KvCache* kv[kMaxRows]; DeltaNetState* dn[kMaxRows]; Qwen35SpecCheckpoint* ck[kMaxRows];
        for (uint32_t g = 0; g < G; ++g) {
            LaneMtp& m = lmtp_[lanes[g]];
            kv[g] = &lane_kv(lanes[g], d); dn[g] = &lane_dn(lanes[g], d);
            ck[g] = dn[g]->ready() ? (m.long_round ? &long_ck_[d] : &m.ck[d]) : nullptr;
            for (uint32_t l = 0; l < uint32_t(m.kvsnap[d].size()); ++l) m.kvsnap[d][l] = kv[g]->length(l);
        }
        LaneVerifyScope verify_scope(true);   // (each card's thread sets its own)
        card_layers_rounds(d, G, T, off, pos0, kv, dn, ck);
        return {};
    };
    if (tp_) { if (auto e = tp_each(walk); !e.empty()) return "tensor parallel: " + e; }
    else if (auto e = walk(0); !e.empty()) return e;
    // the head over every row, then each lane's rows to its own round buffers (forward_stage_verify's)
    const uint32_t hd = plan_.head_dev; Workspace& wh = ws_[hd]; auto& qh = fleet_->dev(hd).queue();
    for (uint32_t g = 0; g < G; ++g)
        qh.memcpy(lmtp_[lanes[g]].d_hid, wh.x + uint64_t(off[g]) * H, uint64_t(T[g]) * H * sizeof(sycl::half));
    rms_norm_f32w(qh, wh.x, output_norm_, wh.x_normed, R, H, cfg_.dense.rms_eps);
    {
        LaneVerifyScope head_scope(true);
        sgemv(hd, wh.x_normed, output_, rows_logits_, H, V, R);
    }
    sycl::event e;
    for (uint32_t g = 0; g < G; ++g) {
        LaneMtp& m = lmtp_[lanes[g]];
        e = qh.memcpy(m.d_all, rows_logits_ + uint64_t(off[g]) * V, uint64_t(T[g]) * V * sizeof(sycl::half));
        m.base = pos0[g]; m.rows = T[g];
        m.have_h = false;
    }
    e.wait();
    return {};
}

std::string Qwen35SplitModel::lane_round_keep(uint32_t lane, uint32_t kept) {
    if (!lmtp_V_ || lane >= lmtp_.size()) return "lane_round_keep: no MTP rounds on the lanes";
    LaneMtp& m = lmtp_[lane];
    if (!m.rows) return "lane_round_keep: lane " + std::to_string(lane) + " has no round";
    if (kept == 0 || kept > m.rows)
        return "lane_round_keep: " + std::to_string(kept) + " of " + std::to_string(m.rows) + " rows";
    if (kept < m.rows)
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            // the copies go into the card's in-order queue ahead of the lane's next step there (the caller submits it after
            // this returns); no host wait (the other card may be in another lane's step)
            auto& q = fleet_->dev(dev).queue();
            DeltaNetState& dn = lane_dn(lane, dev);
            if (dn.ready()) {
                const Qwen35SpecCheckpoint& ck = m.long_round ? long_ck_[dev] : m.ck[dev];
                const uint64_t s_off = uint64_t(kept - 1) * ck.n_lin * ck.state_elems;
                const uint64_t c_off = uint64_t(kept - 1) * ck.n_lin * ck.conv_elems;
                q.memcpy(dn.state_ptr(), ck.ckpt_state + s_off, uint64_t(ck.n_lin) * ck.state_elems * sizeof(float));
                q.memcpy(dn.conv_state_ptr(), ck.ckpt_conv + c_off, uint64_t(ck.n_lin) * ck.conv_elems * sizeof(sycl::half));
            }
            KvCache& kv = lane_kv(lane, dev);
            for (uint32_t l = 0; l < uint32_t(m.kvsnap[dev].size()); ++l) kv.set_length(l, m.kvsnap[dev][l] + kept);
        }
    const uint32_t H = cfg_.dense.hidden;
    // 2026-11-29: the kept positions' context rows for the draft head (all but the last: the next burst's step 0 makes it).
    // Row r is position base + r; the token after it is the round's input r + 1 (a followed draft).
    for (uint32_t j = 1; j < m.rows && j <= kept && j <= 16; ++j)   // draft j was checked (the drafts before it right): right?
        m.policy.observe(j - 1, kept > j);
    if (m.win.kc && kept > 1 && m.round_tok.size() >= kept)
        mtp_.ingest_rows(fleet_->dev(plan_.head_dev).queue(), m.win, m.d_hid, m.round_tok.data() + 1, kept - 1, int64_t(m.base));
    fleet_->dev(plan_.head_dev).queue().memcpy(m.h_last, m.d_hid + uint64_t(kept - 1) * H, uint64_t(H) * sizeof(sycl::half));
    m.have_h = true;
    m.h_pos = m.base + kept - 1;
    m.rows = 0;
    if (m.long_round) { m.long_round = false; long_round_done(lane); }
    return {};
}

// ===========================================================================
// 2026-11-21 TENSOR PARALLEL machinery (the header's note).
// ===========================================================================
// One sum: each card pushes its partial rows into the other card's receive buffer (a peer WRITE from its own in-order
// queue, after the kernels that made them), the two threads swap the push events, and each card adds the other's rows
// to its own once that push has landed (an event dependency on the card, no host wait). Both cards compute
// float(a) + float(b) in the same order of operands' values, so their residuals stay bit-identical. Two receive buffers
// in turn: the other card can only push sum s + 2 after this card's add of sum s (it waits for this card's push of
// s + 1, queued after that add).
void Qwen35SplitModel::tp_ar(uint32_t dev, sycl::half* buf, uint64_t n) {
    static const bool tr = std::getenv("IE_QWEN35_TRACE") != nullptr;   // debug: each block's last row, per card, in call order
    static std::atomic<uint32_t> trn[2] = {{0}, {0}};
    auto trace = [&] {
        if (!tr) return;
        const uint32_t H = cfg_.dense.hidden; std::vector<sycl::half> hb(H);
        fleet_->dev(dev).queue().memcpy(hb.data(), buf + (n - H), uint64_t(H) * 2).wait();
        double sm = 0; for (auto v : hb) sm += std::abs(double(float(v)));
        std::fprintf(stderr, "[trace] dev %u call %u rows %llu block %.4f %g %g\n", dev, trn[dev]++, (unsigned long long)(n / H), sm, double(float(hb[0])), double(float(hb[7])));
    };
    if (!tp_) { trace(); return; }
    auto& q = fleet_->dev(dev).queue();
    const uint64_t s = tp_n_[dev]++;
    const uint32_t k = uint32_t(s & 1), peer = dev ^ 1u;
    // 2026-11-29: a large sum (a prompt chunk's rows) goes through pinned host memory -- this card writes its half there,
    // the other card reads it from its own queue once that write has landed (the header's note at tp_host). Both cards
    // see the same n, so both take the same route. A decode step's 10 KB stays on the peer copy (12-15 us either way).
    static const uint64_t host_min = [] { const char* e = std::getenv("IE_QWEN35_TP_HOST_MIN_KB"); return uint64_t(e ? std::max(0, std::atoi(e)) : 256) * 1024; }();
    const bool via_host = host_min && n * sizeof(sycl::half) >= host_min && ws_[0].tp_host[k] && ws_[1].tp_host[k] &&
                          n <= uint64_t(std::min(ws_[0].T, ws_[1].T)) * cfg_.dense.hidden;
    tp_ev_[dev][k] = via_host ? q.memcpy(ws_[dev].tp_host[k], buf, n * sizeof(sycl::half))
                              : q.memcpy(ws_[peer].tp_rx[k], buf, n * sizeof(sycl::half));
    tp_seq_[dev].store(s + 1, std::memory_order_release);
    while (tp_seq_[peer].load(std::memory_order_acquire) <= s) {
        if (tp_abort_.load(std::memory_order_relaxed)) throw std::runtime_error("the other card's walk stopped");
        std::this_thread::yield();
    }
    const sycl::event got = tp_ev_[peer][k];
    const sycl::half* rx = ws_[dev].tp_rx[k];
    // The other card's push is an event of ANOTHER device's queue, and neither handler::depends_on nor a barrier on it
    // held this card's add back (2026-11-28, the first run on the cards: card 0's FFN sum read its receive buffer before
    // the push had landed -- its own half alone -- and every layer after it was garbage). So this card's THREAD waits
    // for the push; the add then goes into its in-order queue behind the kernels that made its own half.
    sycl::event(got).wait();
    if (via_host) q.memcpy(ws_[dev].tp_rx[k], ws_[peer].tp_host[k], n * sizeof(sycl::half));   // (in order: before the add)
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { buf[i] = sycl::half(float(buf[i]) + float(rx[i])); });    trace();
}

void Qwen35SplitModel::tp_bcast_x(uint32_t T) {
    const uint64_t b = uint64_t(T) * cfg_.dense.hidden * sizeof(sycl::half);
    const sycl::event e = fleet_->dev(0).queue().memcpy(ws_[1].x, ws_[0].x, b);   // a push from card 0
    sycl::event(e).wait();                                    // (a host wait, as in tp_ar: the push is another queue's event)
}

std::string Qwen35SplitModel::tp_each(const std::function<std::string(uint32_t)>& fn) {
    {
        std::lock_guard<std::mutex> lk(tp_mu_);
        if (!tp_thr_.joinable()) tp_thr_ = std::thread([this] { tp_twin_loop(); });
        tp_job_ = &fn;
        ++tp_go_;
    }
    tp_cv_.notify_all();
    std::string e0;
    try { e0 = fn(0); }
    catch (const sycl::exception& x) { e0 = x.what(); }
    catch (const std::exception& x) { e0 = x.what(); }
    if (!e0.empty()) tp_abort_.store(true);
    std::string e1;
    {
        std::unique_lock<std::mutex> lk(tp_mu_);
        tp_done_cv_.wait(lk, [&] { return tp_done_ == tp_go_; });
        e1 = tp_err_;
        tp_job_ = nullptr;
    }
    if (e0.empty() && e1.empty()) return {};
    // a walk stopped part-way: both cards drained, the sums' counters back in step for the next step
    for (uint32_t d = 0; d < 2; ++d) try { fleet_->dev(d).queue().wait(); } catch (...) {}
    tp_n_[0] = tp_n_[1] = 0;
    tp_seq_[0].store(0); tp_seq_[1].store(0);
    tp_abort_.store(false);
    return !e0.empty() ? "card 0: " + e0 : "card 1: " + e1;
}

void Qwen35SplitModel::tp_twin_loop() {
    uint64_t seen = 0;
    for (;;) {
        const std::function<std::string(uint32_t)>* f = nullptr;
        {
            std::unique_lock<std::mutex> lk(tp_mu_);
            tp_cv_.wait(lk, [&] { return tp_quit_ || tp_go_ != seen; });
            if (tp_quit_) return;
            seen = tp_go_;
            f = tp_job_;
        }
        std::string e;
        try { e = (*f)(1); if (e.empty()) fleet_->dev(1).queue().wait(); }
        catch (const sycl::exception& x) { e = x.what(); }
        catch (const std::exception& x) { e = x.what(); }
        if (!e.empty()) tp_abort_.store(true);
        { std::lock_guard<std::mutex> lk(tp_mu_); tp_err_ = e; tp_done_ = seen; }
        tp_done_cv_.notify_all();
    }
}

std::string Qwen35SplitModel::rows_off_reason() const {
    if (lane_kv_.empty() || !rows_logits_) return "the request lanes are not initialised";
    if (!output_.int_dot()) return "the head is not Q8_0/Q6_K/Q5_K/Q4_K";
    // a projection without the batched int-dot (Q8_0-SoA or the c32 K-quants) would run its G rows through the prefill GEMM
    // (another rounding than one row's GEMV)
    for (uint32_t L = 0; L < layers_.size(); ++L) {
        const LayerW& l = layers_[L];
        const std::string at = " (layer " + std::to_string(L) + ")";
        if (l.is_linear) {
            if (!l.attn_qkv.int_dot() || !l.attn_gate.int_dot() || !l.ssm_out.int_dot())
                return "a DeltaNet projection is not Q8_0/Q6_K/Q5_K/Q4_K" + at;
        } else if (!l.attn_q.int_dot() || !l.attn_k.int_dot() || !l.attn_v.int_dot() || !l.attn_output.int_dot()) {
            return "an attention projection is not Q8_0/Q6_K/Q5_K/Q4_K" + at;
        }
        if (!l.ffn_gate.int_dot() || !l.ffn_up.int_dot() || !l.ffn_down.int_dot())
            return "an FFN projection is not Q8_0/Q6_K/Q5_K/Q4_K" + at;
    }
    return {};
}

// ===========================================================================
// PIPELINED PREFILL (2 cards): the serial layer-split leaves each card idle
// while the other computes. For prefill, chunk c+1's card-0 pass can overlap
// chunk c's card-1 pass (each card's in-order queue serializes ITS chunks; the
// only cross-card dependency is the residual handoff). Host staging is
// ping-ponged so the host never blocks on card 1. Same per-chunk math as
// forward() — a lean prefill-only stage (no prof/ckpt/int8-decode branches).
// ===========================================================================
void Qwen35SplitModel::stage_card_prefill(uint32_t dev, uint32_t T, uint32_t start_pos, bool mrope) {
    Workspace& w = ws_[dev];
    auto& q = fleet_->dev(dev).queue();
    const Qwen35Config& C = wcfg();   // one card's dimensions (tensor parallel: half the heads / FFN)
    const DenseConfig& dc = C.dense;
    const uint32_t H    = dc.hidden;
    const uint32_t HD   = dc.head_dim;
    const uint32_t N_q  = dc.n_q_heads  * HD;
    const uint32_t N_qg = N_q * 2u;
    const uint32_t N_kv = dc.n_kv_heads * HD;
    const uint32_t F    = dc.ffn;
    const uint32_t rope_n = dc.rope_dim;
    const float    eps  = dc.rms_eps;
    const uint32_t n_layers = C.n_transformer_layers();
    const uint32_t n_kv = dc.n_kv_heads;
    const uint64_t per_layer_kv =
        uint64_t(n_kv) * (kv_at(dev).ready() ? kv_at(dev).config().max_ctx : 0u) * HD;

    static const bool no_tile = std::getenv("IE_QWEN35_NO_FA2_TILE") != nullptr;
    static const uint32_t tile_minctx = []() -> uint32_t {
        const char* e = std::getenv("IE_QWEN35_FA2_TILE_MINCTX");
        if (!e) return 6144u;
        int v = std::atoi(e); return v > 0 ? uint32_t(v) : 6144u;
    }();

    // Opt-in: XMX rounds P to half and combines split-K partials in a different order
    // than tilew. A small logit difference can change a near-tied greedy choice.
    static const bool tiny_xmx = [] {
        const char* e = std::getenv("IE_Q27_TP_TAIL_XMX");
        return e && std::strcmp(e, "1") == 0;
    }();
    FaDecodeRowsPlan tail_plan;
    bool tail = false;
    auto& cache = kv_at(dev);
    const uint64_t end = uint64_t(start_pos) + T;
    if (tiny_xmx && tp_ && !no_tile && dc.n_q_heads == 12 && n_kv == 2 && HD == 256 &&
        T >= 2 && T <= kMaxRows && T <= kFaDecodeRowsMax && start_pos >= 8192 && end >= tile_minctx &&
        cache.ready() && !cache.is_int8() && end + 15 <= cache.config().max_ctx &&
        q35::xmx_decode(start_pos, cache.config().max_ctx) &&
        dev < rows_partials_.size() && dev < rows_table_.size() && rows_partials_[dev] && rows_table_[dev]) {
        // One plan/upload per piece, using only the serving lanes' existing per-card workspace.
        FaDecodeRow rows[kFaDecodeRowsMax];
        for (uint32_t i = 0; i < T; ++i)
            rows[i] = {cache.k_ptr(), cache.v_ptr(), per_layer_kv, start_pos + i, cache.config().max_ctx, FaDecodeKind::kXmx};
        tail = fa2_decode_rows_plan(q, rows, T, dc.n_q_heads, n_kv, HD, rows_partials_floats_, rows_table_[dev], tail_plan)
            && tail_plan.desc[1].n == T;
    }

    static const bool enable_m16 = [] {
        const char* e = std::getenv("IE_Q27_TP_TAIL_M16");
        return e && std::strcmp(e, "1") == 0;
    }();
    const bool small = enable_m16 && tp_ && dev < 2 && dc.n_q_heads == 12 && n_kv == 2 && HD == 256 &&
                       start_pos > 0 && cache.ready() && !cache.is_int8() && T >= 2 && T <= 16 && w.T >= 64;
    // Only these layer projections have full workspace input AND output rows. Never pass this
    // permission to a head, rows/verify walk, or another card. No new activation allocation.
    auto project = [&](sycl::half* input, const SplitW& weight, sycl::half* output, uint32_t K, uint32_t N) {
        return sgemv(dev, input, weight, output, K, N, T, false, small ? input + uint64_t(T) * K : nullptr);
    };
    g_pf27.start(dev, q);
    sgemv_pad_[dev & 3u] = true;    // (this card's walk only: the header's note)
    for (uint32_t L = 0; L < n_layers; ++L) {
        if (!on_dev(L, dev)) continue;
        const LayerW& w_l = lay(dev, L);
        rms_norm_f32w(q, w.x, w_l.attn_norm, w.x_normed, T, H, eps);
        g_pf27.mark(dev, q, PfProf27::kElem);
        if (w_l.is_linear) {
            const uint32_t SKH = C.ssm_n_k_heads;
            const uint32_t SVH = C.ssm_n_v_heads;
            const uint32_t SHD = C.ssm_state;
            const uint32_t SI  = C.ssm_inner;
            const uint32_t conv_ch = SI + 2u * SKH * SHD;
            const uint32_t kw  = SKH * SHD;
            const uint32_t rep = SVH / SKH;
            const float qscale = 1.0f / sycl::sqrt(float(SHD));
            project(w.x_normed, w_l.attn_qkv, w.dn_qkv, H, conv_ch);
            sycl::half* conv_state = dn_at(dev).conv_state_ptr() +
                uint64_t(dn_local_[L]) * dn_at(dev).conv_elems_per_layer();
            depthwise_conv1d_causal(q, w.dn_qkv, w_l.ssm_conv1d_fp16, conv_state,
                                    w.dn_conv, T, conv_ch, C.ssm_conv_kernel);
            cast_qkv_split_fp16_to_fp32(q, w.dn_conv, w.dn_qpre, w.dn_kpre, w.dn_vpre, T, kw, SI);
            l2_norm_scale(q, w.dn_qpre, w.dn_qpre, T * SKH, SHD, qscale, 1e-6f);
            l2_norm_scale(q, w.dn_kpre, w.dn_kpre, T * SKH, SHD, 1.0f,   1e-6f);
            repeat_interleave_heads(q, w.dn_qpre, w.dn_qrep, T, SKH, SHD, rep);
            repeat_interleave_heads(q, w.dn_kpre, w.dn_krep, T, SKH, SHD, rep);
            const uint32_t SVHp = ((SVH + 63u) / 64u) * 64u;
            dense::gemv_q_T(q, w.x_normed, w_l.ssm_alpha, w.dn_alpha64, H, SVHp, T);
            dense::gemv_q_T(q, w.x_normed, w_l.ssm_beta,  w.dn_beta64,  H, SVHp, T);
            extract_cols(q, w.dn_alpha64, w.dn_alpha_h, T, SVH, SVHp);
            extract_cols(q, w.dn_beta64,  w.dn_beta_h,  T, SVH, SVHp);
            compute_g_beta_h16(q, w.dn_alpha_h, w.dn_beta_h, w_l.ssm_a, w_l.ssm_dt_bias,
                               w.dn_g, w.dn_beta, T, SVH);
            g_pf27.mark(dev, q, PfProf27::kDnMisc);
            float* state_layer = dn_at(dev).state_ptr() +
                uint64_t(dn_local_[L]) * dn_at(dev).state_elems_per_layer();
            if (dn_scan_on() && T >= kAttnGemmMinT && SHD == 128)   // P4 B48
                deltanet_scan_prefill(q, w.dn_qrep, w.dn_krep, w.dn_vpre, w.dn_g, w.dn_beta, state_layer, w.dn_out, T, SVH);
            else
            deltanet_recurrence(q, w.dn_qrep, w.dn_krep, w.dn_vpre, w.dn_g, w.dn_beta,
                                state_layer, w.dn_out, /*B=*/1, T, SVH, SHD, SHD);
            g_pf27.mark(dev, q, PfProf27::kDnScan);
            project(w.x_normed, w_l.attn_gate, w.dn_z, H, SI);
            gated_rms_norm(q, w.dn_out, w.dn_z, w_l.ssm_norm_fp16, w.dn_qkv,
                           T * SVH, SHD, eps);
            g_pf27.mark(dev, q, PfProf27::kDnMisc);
            project(w.dn_qkv, w_l.ssm_out, w.attn_block, SI, H);
        } else {
            project(w.x_normed, w_l.attn_q, w.qg, H, N_qg);
            split_q_gate_per_head(q, w.qg, w.q, w.gate, T, dc.n_q_heads, HD);
            project(w.x_normed, w_l.attn_k, w.k, H, N_kv);
            project(w.x_normed, w_l.attn_v, w.v, H, N_kv);
            rms_norm_f32w(q, w.q, w_l.attn_q_norm, w.q, T * dc.n_q_heads,  HD, eps);
            rms_norm_f32w(q, w.k, w_l.attn_k_norm, w.k, T * dc.n_kv_heads, HD, eps);
            if (mrope) {   // P4 B45 vision: the 3-stream M-RoPE (== rope_partial when the streams are equal)
                rope_imrope3(q, w.q, w.positions3, w.q, T, dc.n_q_heads,  HD, rope_n, dc.rope_theta);
                rope_imrope3(q, w.k, w.positions3, w.k, T, dc.n_kv_heads, HD, rope_n, dc.rope_theta);
            } else {
            rope_partial(q, w.q, w.positions, w.q, T, dc.n_q_heads,  HD, rope_n, dc.rope_theta);
            rope_partial(q, w.k, w.positions, w.k, T, dc.n_kv_heads, HD, rope_n, dc.rope_theta);
            }
            g_pf27.mark(dev, q, PfProf27::kElem);
            auto& kvc = kv_at(dev);
            const uint32_t li = kv_local_[L];
            sycl::half* kc = kvc.k_ptr() + per_layer_kv * li;
            sycl::half* vc = kvc.v_ptr() + per_layer_kv * li;
            const uint32_t max_ctx = kvc.config().max_ctx;
            // prefill leaves only (same gates as forward): tile at ctx≥minctx.
            if (w.ag.s && T >= kAttnGemmMinT) {   // P4 B48
                full_attention_prefill_gemm(q, w.q, w.k, w.v, kc, vc, w.attn_out, T, start_pos,
                                            dc.n_q_heads, dc.n_kv_heads, HD, max_ctx, w.ag);
            } else if (tail && kvc.length(li) == start_pos) {
                // Append all post-RoPE keys and raw values before reading the common prefix.
                // group_end protects the other fresh rows from the XMX append's padding;
                // each query still masks at start_pos+i. Queue is in order.
                kvc.append(q, li, start_pos, T, w.k, w.v);
                full_attention_fa2_decode_rows_shared(q, tail_plan, w.q, w.k, w.v, w.attn_out,
                                                      rows_partials_[dev], li, start_pos + T);
            } else if (!no_tile && HD == 256 && (start_pos + T) >= tile_minctx) {
                full_attention_fa2_prefill_tile_gemma(
                    q, w.q, w.k, w.v, kc, vc, w.attn_out, T, start_pos,
                    dc.n_q_heads, dc.n_kv_heads, HD, max_ctx, 0);
            } else {
                full_attention(q, w.q, w.k, w.v, kc, vc, w.attn_out, T, start_pos,
                               dc.n_q_heads, dc.n_kv_heads, HD, max_ctx);
            }
            if (kvc.is_int8()) kvc.quantize_to_int8(q, li, start_pos, T);
            kvc.set_length(li, start_pos + T);
            g_pf27.mark(dev, q, PfProf27::kAttn);
            sigmoid_gate(q, w.attn_out, w.gate, w.attn_out, uint64_t(T) * N_q);
            g_pf27.mark(dev, q, PfProf27::kElem);
            project(w.attn_out, w_l.attn_output, w.attn_block, N_q, H);
        }
        tp_ar(dev, w.attn_block, uint64_t(T) * H);
        residual_add_rms_norm_fused(q, w.x, w.attn_block, w_l.post_attn_norm,
                                    w.x_normed, T, H, eps);
        g_pf27.mark(dev, q, PfProf27::kElem);
        project(w.x_normed, w_l.ffn_gate, w.ffn_gate, H, F);
        project(w.x_normed, w_l.ffn_up,   w.ffn_up,   H, F);
        swiglu(q, w.ffn_gate, w.ffn_up, w.ffn_h, uint64_t(T) * F);
        g_pf27.mark(dev, q, PfProf27::kElem);
        project(w.ffn_h, w_l.ffn_down, w.attn_block, F, H);
        tp_ar(dev, w.attn_block, uint64_t(T) * H);
        residual_add(q, w.x, w.attn_block, w.x, uint64_t(T) * H);
        g_pf27.mark(dev, q, PfProf27::kElem);
    }
    sgemv_pad_[dev & 3u] = false;
    g_pf27.stop(dev);
}

std::string Qwen35SplitModel::ensure_pipe_feed(uint32_t rows) {
    if (pipe_feed_[0].cap >= rows && pipe_feed_[1].cap >= rows) return {};
    DeviceAllocator& a1 = fleet_->dev(1);
    try { a1.queue().wait(); } catch (const sycl::exception&) {}   // no feed in flight reads the slots freed below
    auto drop = [&] {
        for (PipeFeed& f : pipe_feed_) { a1.free_host(f.x); a1.free_host(f.pos); a1.free_host(f.p3); f = PipeFeed{}; }
    };
    drop();
    const uint32_t H = cfg_.dense.hidden;
    for (PipeFeed& f : pipe_feed_) {
        f.x   = static_cast<sycl::half*>(a1.malloc_host(uint64_t(rows) * H * sizeof(sycl::half)));
        f.pos = static_cast<int32_t*>(a1.malloc_host(uint64_t(rows) * sizeof(int32_t)));
        f.p3  = static_cast<int32_t*>(a1.malloc_host(uint64_t(rows) * 3 * sizeof(int32_t)));
        if (!f.x || !f.pos || !f.p3) {   // both slots or neither: a half-made feed must not pass the check above
            drop();
            return "pipeline: pinned feed alloc failed (" + std::to_string(rows) + " rows)";
        }
    }
    for (PipeFeed& f : pipe_feed_) f.cap = rows;
    return {};
}

std::string Qwen35SplitModel::forward_pipelined(const int32_t* ids, uint32_t T_total,
                                                uint32_t start_pos, bool reset_kv,
                                                uint32_t chunk,
                                                sycl::half* out_logits_host,
                                                sycl::half* hidden_last_dev) {
    if (T_total == 0) return "pipeline: T == 0";
    if (tp_ || n_dev_ != 2 || plan_.embed_dev != 0 || plan_.head_dev != 1 || chunk == 0)   // (tensor parallel: no card pipeline, its two cards are one stage)
        return "pipeline: unsupported topology";
    const DenseConfig& dc = cfg_.dense;
    const uint32_t H = dc.hidden, V = dc.vocab;
    const float eps = dc.rms_eps;
    const uint32_t max_T = std::min<uint32_t>(chunk, T_total);
    if (ws_.size() != n_dev_) ws_.assign(n_dev_, {});   // same guard as forward()
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (auto m = ensure_ws(dev, max_T); !m.empty()) return m;
    if (reset_kv) {
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            if (dn_[dev].ready()) dn_[dev].reset(fleet_->dev(dev).queue());
            if (kv_[dev].ready()) kv_[dev].reset();
        }
    }
    std::vector<int32_t> pos_all(T_total);
    for (uint32_t t = 0; t < T_total; ++t) pos_all[t] = int32_t(start_pos + t);
    std::vector<int32_t> p3_host;   // P4 B45 vision: this chunk's [3, n] M-RoPE slice

    auto& q0 = fleet_->dev(0).queue();
    DeviceAllocator& a0 = fleet_->dev(0);
    auto& q1 = fleet_->dev(1).queue();
    // Ping-pong host staging for the residual handoff — the host waits only on
    // card 0 (fast) and on card 1's FEED of two chunks ago (frees the slot),
    // never on card 1's compute → card 0 runs chunk c+1 while card 1 runs c.
    // 2026-10-20: the slots are pinned in card 1's context (pipe_feed_); card 0's ids / positions go through its own
    // pinned ring and its residual rows straight into the slot (host USM: copied directly), so no copy here reads
    // pageable memory; ev_slot[s] is the LAST of slot s's copies (in-order queue).
    if (auto m = ensure_pipe_feed(max_T); !m.empty()) return m;
    sycl::event ev_slot[2];
    bool ev_valid[2] = {false, false};

    uint32_t pos = 0, c = 0, last_n = 0;
    while (pos < T_total) {
        const uint32_t n  = std::min<uint32_t>(chunk, T_total - pos);
        last_n = n;
        const uint32_t sp = start_pos + pos;
        // card 0: ids + positions + embed + its layers (enqueue, in-order; the uploads through card 0's pinned slots).
        a0.h2d_async(ws_[0].ids, ids + pos, n * sizeof(int32_t));
        a0.h2d_async(ws_[0].positions, pos_all.data() + pos, n * sizeof(int32_t));
        const int32_t* p3 = nullptr;
        if (vis_.n) {
            p3_host.resize(size_t(3) * n);
            qwen4_mrope3_slice(vis_.mrope3.data(), vis_.n, vis_.delta, sp, n, p3_host.data());
            p3 = p3_host.data();
            a0.h2d_async(ws_[0].positions3, p3, size_t(3) * n * sizeof(int32_t));
        }
        if (token_embd_dtype_ == DType::kQ4_K)
            embedding_lookup_q4k(q0, ws_[0].ids, token_embd_, ws_[0].x, n, H);
        else if (token_embd_dtype_ == DType::kQ8_0)
            embedding_lookup_q8_0(q0, ws_[0].ids, token_embd_, ws_[0].x, n, H);
        else if (token_embd_dtype_ == DType::kQ5_K)
            embedding_lookup_q5k(q0, ws_[0].ids, token_embd_, ws_[0].x, n, H);
        else
            embedding_lookup_q6k(q0, ws_[0].ids, token_embd_, ws_[0].x, n, H);
        splice_vision(ws_[0].x, sp, n, vis_);   // P4 B45: the image rows (in-order: after the gather)
        stage_card_prefill(0, n, sp, vis_.n != 0);
        // residual → host stage (waits card 0 only; in-order queue orders the copy
        // after the layer ops). Reusing stage s requires card 1's feed of chunk
        // c-2 to have completed (ping-pong invariant).
        const int s = int(c & 1);
        if (ev_valid[s]) ev_slot[s].wait();
        PipeFeed& f = pipe_feed_[s];
        a0.d2h(f.x, ws_[0].x, uint64_t(n) * H * sizeof(sycl::half));
        std::memcpy(f.pos, pos_all.data() + pos, n * sizeof(int32_t));
        if (p3) std::memcpy(f.p3, p3, size_t(3) * n * sizeof(int32_t));
        // card 1: feed + positions + its layers — ENQUEUE ONLY (the overlap:
        // the host loops on to card 0's next chunk while card 1 computes).
        q1.memcpy(ws_[1].x, f.x, uint64_t(n) * H * sizeof(sycl::half));
        ev_slot[s] = q1.memcpy(ws_[1].positions, f.pos, n * sizeof(int32_t));
        if (p3) ev_slot[s] = q1.memcpy(ws_[1].positions3, f.p3, size_t(3) * n * sizeof(int32_t));
        ev_valid[s] = true;
        stage_card_prefill(1, n, sp, vis_.n != 0);
        pos += n; ++c;
    }
    q1.wait();
    // final norm + lm_head on head_dev(=1): last token's logits → host. Only the
    // LAST row of the final chunk matters (same math as forward()'s tail on that row).
    {
        Workspace& w = ws_[1];
        const sycl::half* xlast = w.x + uint64_t(last_n - 1) * H;
        if (hidden_last_dev)   // spec conditioning: pre-norm hidden of the last token
            q1.memcpy(hidden_last_dev, xlast, uint64_t(H) * sizeof(sycl::half));
        rms_norm_f32w(q1, xlast, output_norm_, w.x_normed, 1, H, eps);
        sycl::half* d_logits = w.logits;   // persistent [V] (ensure_ws, head_dev)
        if (!d_logits) return "pipeline: logits scratch missing";
        sgemv(1, w.x_normed, output_, d_logits, H, V, 1).wait();
        fleet_->dev(1).d2h(out_logits_host, d_logits, uint64_t(V) * sizeof(sycl::half));
    }
    g_pf27.report(T_total);
    return {};
}

// ===========================================================================
// MTP self-speculative decode on the split path (--spec, greedy; near-lossless -- rare near-tie flips vs plain, 2026-10-15).
// Same draft→verify→accept→commit machinery as Qwen35DenseModel::spec_loop_,
// with per-card KV/DeltaNet bookkeeping. The NextN head lives on head_dev.
// ===========================================================================
std::string Qwen35SplitModel::load_mtp_head(const GgufReader& g, uint32_t max_ctx) {
    if (!fleet_) return "load_mtp_head: model not loaded";
    if (auto e = mtp_.load(fleet_->dev(plan_.head_dev), g, cfg_, max_ctx); !e.empty()) return e;
    // Borrow the model's Q8_0-SoA lm_head (head_dev = the MTP head's device):
    // halves the draft's dominant per-step head-GEMV bytes.
    if (output_.q8_qs) mtp_.use_soa_lm_head(output_.q8_qs, output_.q8_d);
    return {};
}

// ===========================================================================
// P4 B48: speculation as a step of a normal decode loop (the header's note).
// ===========================================================================
namespace {
bool q27_lookup_on() {
    static const bool on = [] { const char* e = std::getenv("IE_QWEN35_LOOKUP"); return !(e && *e && std::atoi(e) == 0); }();
    return on;
}
uint32_t q27_lookup_min() {
    static const uint32_t v = [] { const char* e = std::getenv("IE_QWEN35_LOOKUP_MIN"); const int n = e ? std::atoi(e) : 8;
                                   return uint32_t(n >= 2 ? n : 8); }();
    return v;
}
}  // namespace

std::string Qwen35SplitModel::spec_step_init(uint32_t K, bool implicit_k) {
    if (!mtp_.loaded) return "spec_step: MTP head not loaded";
    static const bool opt_in = [] { const char* v = std::getenv("IE_QWEN35_SERIAL_ROUND_ADAPT"); return v && std::strcmp(v, "1") == 0; }();
    const bool adaptive = implicit_k && opt_in;
    const uint32_t fixed_rows = std::clamp(K, 2u, 16u);
    const uint32_t V = adaptive ? SpecStep::kAdaptiveMax : fixed_rows; // MTP checkpoint ceiling, not the lookup probe width
    SpecStep& s = ss_;
    if (s.V == V && s.adaptive == adaptive) return {};
    if (s.V != 0) return "spec_step: already initialised for another K";
    const uint32_t H = cfg_.dense.hidden, vocab = cfg_.dense.vocab, hd = plan_.head_dev;
    // P4 B52: room for a lookup round (IE_QWEN35_LOOKUP_ROWS, 3..16; the batched verify kernels take up to 16 rows)
    static const uint32_t look_rows = [] { const char* e = std::getenv("IE_QWEN35_LOOKUP_ROWS"); const int n = e ? std::atoi(e) : int(kLookRows);
                                           return uint32_t(std::min(16, std::max(3, n))); }();
    const uint32_t cap = q27_lookup_on() ? std::max(fixed_rows, look_rows) : fixed_rows;
    const uint32_t ckpt_rows = std::max(V, cap);
    auto& ha = fleet_->dev(hd);
    s.ckpts.clear();
    s.ckpts.resize(n_dev_);
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (dn_[dev].ready())
            if (auto e = s.ckpts[dev].init(fleet_->dev(dev), dn_[dev], ckpt_rows); !e.empty())
                return "spec_step ckpt dev " + std::to_string(dev) + ": " + e;
    s.kvsnap.assign(n_dev_, {});
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (kv_[dev].ready()) s.kvsnap[dev].resize(kv_[dev].config().n_layers_full);
    // P4 B52 (4): fast lookup rounds of up to IE_QWEN35_LOOKUP_FAST rows (default 128, 0 = off, at most 256) through
    // the PREFILL kernels: one read of the weights for the whole round where the exact batched kernels cost ~7.5 ms a
    // row. Their rows are the prefill path's numerics (as a prompt's rows are), not the decode kernels'.
    static const uint32_t fast_env = [] { const char* e = std::getenv("IE_QWEN35_LOOKUP_FAST"); const int n = e ? std::atoi(e) : 128;
                                          return uint32_t(std::min(256, std::max(0, n))); }();
    s.fast_rows = (q27_lookup_on() && fast_env > cap) ? fast_env : 0;
    const uint32_t rows_max = std::max(ckpt_rows, s.fast_rows);
    if (s.fast_rows) {
        s.snap_state.assign(n_dev_, nullptr); s.snap_conv.assign(n_dev_, nullptr);
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            if (!dn_[dev].ready()) continue;
            const uint64_t nl = dn_[dev].config().n_layers_linear;
            s.snap_state[dev] = static_cast<float*>(fleet_->dev(dev).malloc(nl * dn_[dev].state_elems_per_layer() * sizeof(float)));
            s.snap_conv[dev]  = static_cast<sycl::half*>(fleet_->dev(dev).malloc(nl * dn_[dev].conv_elems_per_layer() * sizeof(sycl::half)));
            if (!s.snap_state[dev] || !s.snap_conv[dev]) return "spec_step snapshot alloc failed";
            owned_[dev].push_back(s.snap_state[dev]); owned_[dev].push_back(s.snap_conv[dev]);
        }
        s.scratch_logits.resize(vocab);
    }
    s.d_hid  = static_cast<sycl::half*>(ha.malloc(uint64_t(rows_max) * H * sizeof(sycl::half)));
    s.d_all  = static_cast<sycl::half*>(ha.malloc(uint64_t(rows_max) * vocab * sizeof(sycl::half)));
    s.h_last = static_cast<sycl::half*>(ha.malloc(uint64_t(H) * sizeof(sycl::half)));
    for (void* p : {static_cast<void*>(s.d_hid), static_cast<void*>(s.d_all), static_cast<void*>(s.h_last)})
        if (p) owned_[hd].push_back(p);
    if (!s.d_hid || !s.d_all || !s.h_last) return "spec_step scratch alloc failed";
    mtp_.win_alloc(s.win);   // optional, as for lanes: null storage selects the burst-private cache
    s.vin.assign(rows_max, 0);
    s.cap = cap;
    s.drafted.reserve(rows_max - 1);
    s.adaptive = adaptive;
    s.V = V;
    return {};
}

void Qwen35SplitModel::spec_step_context(const int32_t* ids, uint32_t n) {
    SpecStep& s = ss_;
    s.idx_on = q27_lookup_on() && s.cap >= 3;
    if (!s.idx_on) return;
    s.idx.reset(std::vector<int32_t>(ids, ids + n));
}

void Qwen35SplitModel::spec_step_reset() {
    static const bool prof = std::getenv("IE_QWEN35_PROFILE") != nullptr;
    if (prof && (ss_.rounds || ss_.plain))
        std::fprintf(stderr, "[qwen35split SPEC-STEP] rounds=%llu rows answered without a forward=%llu plain steps=%llu "
                     "(%.3f tokens a forward) cooldowns=%llu; lookup rounds=%llu drafted=%llu accepted=%llu\n",
                     (unsigned long long)ss_.rounds, (unsigned long long)ss_.hits,
                     (unsigned long long)ss_.plain,
                     double(ss_.rounds + ss_.hits + ss_.plain) / double(ss_.rounds + ss_.plain),
                     (unsigned long long)ss_.cooldowns, (unsigned long long)ss_.look_rounds,
                     (unsigned long long)ss_.look_rows, (unsigned long long)ss_.look_hits);
    if (prof && ss_.fast_rounds)
        std::fprintf(stderr, "[qwen35split SPEC-STEP] fast lookup rounds=%llu, re-run after a miss=%llu\n",
                     (unsigned long long)ss_.fast_rounds, (unsigned long long)ss_.fast_redo);
    if (prof && ss_.rounds)
        std::fprintf(stderr, "[qwen35split SPEC-STEP] MTP draft ids=%llu window cap=%u retained=%u\n",
                     (unsigned long long)ss_.mtp_ids, ss_.win.kc ? mtp_.win_cap : 0u, ss_.win.n);
    if (ss_.adaptive) {
        if (prof && ss_.rounds) {
            std::fprintf(stderr, "[qwen35split SPEC-STEP] adaptive normal rounds by total verify rows:");
            for (uint32_t r = 2; r <= ss_.V; ++r)
                std::fprintf(stderr, " %u=%llu", r, (unsigned long long)ss_.width_rounds[r]);
            std::fprintf(stderr, "\n");
        }
        for (auto& n : ss_.width_rounds) n = 0;
    }
    ss_.policy = RoundPolicy{}; // a new generation or restored state starts with the lane priors
    ss_.mtp_ids = 0;
    ss_.win.n = 0; ss_.win.last = -2;
    ss_.look_rounds = ss_.look_rows = ss_.look_hits = ss_.fast_rounds = ss_.fast_redo = 0;
    ss_.have_h = false;
    ss_.n_rows = ss_.next = 0;
    ss_.rounds = ss_.hits = ss_.plain = ss_.cooldowns = 0;
    ss_.win_fwd = ss_.win_tok = ss_.cooldown = 0;
    ss_.look_streak = ss_.look_block = 0;
}

std::string Qwen35SplitModel::spec_step_flush() {
    SpecStep& s = ss_;
    if (!s.n_rows) return {};
    auto save_prefix = [&] {
        // Row base+i is (verified hidden[i], consumed input[i+1]). The input at base
        // already supplied the preceding context row. Never promote recursive draft KV.
        auto& qh = fleet_->dev(plan_.head_dev).queue();
        if (s.win.kc && s.next > 1)
            mtp_.ingest_rows(qh, s.win, s.d_hid, s.vin.data() + 1, s.next - 1, int64_t(s.base));
        const uint32_t H = cfg_.dense.hidden;
        qh.memcpy(s.h_last, s.d_hid + uint64_t(s.next - 1) * H, uint64_t(H) * sizeof(sycl::half)).wait();
        s.have_h = true; s.h_pos = s.base + s.next - 1;
    };
    if (s.next < s.n_rows && s.look_round) {   // a lookup round that was not followed to its end
        s.look_streak = 0;
        if (s.next < 3) s.look_block = kLookBlock;
    }
    if (s.next < s.n_rows && s.fast_round) {
        // A fast round has no per-row checkpoints: back to the state before it, then the followed rows again.
        const uint32_t accepted = s.next;
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            auto& qd = fleet_->dev(dev).queue();
            if (dn_[dev].ready()) {
                const uint64_t nl = dn_[dev].config().n_layers_linear;
                qd.memcpy(dn_[dev].state_ptr(), s.snap_state[dev], nl * dn_[dev].state_elems_per_layer() * sizeof(float));
                qd.memcpy(dn_[dev].conv_state_ptr(), s.snap_conv[dev], nl * dn_[dev].conv_elems_per_layer() * sizeof(sycl::half));
                qd.wait();
            }
            for (uint32_t l = 0; l < uint32_t(s.kvsnap[dev].size()); ++l) kv_[dev].set_length(l, s.kvsnap[dev][l]);
        }
        save_prefix();   // use the original verified hidden rows before replay
        if (auto e = forward(s.vin.data(), accepted, s.base, /*reset_kv=*/false, s.scratch_logits.data(), nullptr, nullptr, nullptr);
            !e.empty()) return "spec_step fast re-run: " + e;
        ++s.fast_redo;
    } else if (s.next < s.n_rows) {   // rows [next, n_rows) were not followed: the state goes back to base + next
        const uint32_t accepted = s.next;
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            if (dn_[dev].ready())
                if (auto e = s.ckpts[dev].commit_to_n(fleet_->dev(dev).queue(), dn_[dev], accepted); !e.empty())
                    return "spec_step commit dev " + std::to_string(dev) + ": " + e;
            for (uint32_t l = 0; l < uint32_t(s.kvsnap[dev].size()); ++l)
                kv_[dev].set_length(l, s.kvsnap[dev][l] + accepted);
        }
        save_prefix();
    } else {
        save_prefix();   // fully consumed; the verifier needs no rollback
    }
    s.n_rows = s.next = 0;
    return {};
}

std::string Qwen35SplitModel::spec_step(int32_t token, uint32_t pos, sycl::half* logits_host,
                                        const SpecDraftSampling* ds) {
    SpecStep& s = ss_;
    if (s.V == 0) return "spec_step: not initialised";
    if (s.idx_on) s.idx.push(token);   // every token the caller forwards, in order: the history the lookup reads
    if (s.look_block) --s.look_block;
    const uint32_t H = cfg_.dense.hidden, vocab = cfg_.dense.vocab;
    auto& qh = fleet_->dev(plan_.head_dev).queue();
    const uint64_t row_bytes = uint64_t(vocab) * sizeof(sycl::half);

    // A verified row for exactly this position and input token: its logits are already there.
    const bool checked = s.next < s.n_rows && pos == s.base + s.next;
    const bool matched = checked && token == s.vin[s.next];
    // One observation exactly when the caller supplies the actual next input. A flush, end or reset is not a rejection.
    if (checked && s.adaptive && !s.look_round) s.policy.observe(s.next - 1, matched);
    if (matched) {
        fleet_->dev(plan_.head_dev).d2h(logits_host, s.d_all + uint64_t(s.next) * vocab, row_bytes);
        ++s.next; ++s.hits; ++s.win_tok;
        if (s.look_round) ++s.look_hits;
        if (s.next == s.n_rows) {   // the round is used up: the state is at pos + 1, as after a plain step
            if (s.look_round) ++s.look_streak;
            return spec_step_flush();
        }
        return {};
    }
    if (auto e = spec_step_flush(); !e.empty()) return e;

    // A round costs a draft and V rows where a plain step costs one row (73 against 59 ms at V = 3): below about 1.25
    // tokens a forward speculation loses. Every kSpecWindow forwards the window's rate is checked, and a rate under
    // kSpecMinRate runs kSpecCooldown plain steps (each exports its hidden, so the next round starts at once).
    // (24 / 1.3 / 64 fired on ordinary swings and cost 5-11 % on two of four server requests, 2026-10-04.)
    constexpr uint32_t kSpecWindow = 64, kSpecCooldown = 32;
    constexpr double   kSpecMinRate = 1.2;
    if (s.win_fwd >= kSpecWindow) {
        if (double(s.win_tok) / double(s.win_fwd) < kSpecMinRate) { s.cooldown = kSpecCooldown; ++s.cooldowns; }
        s.win_fwd = s.win_tok = 0;
    }
    const uint32_t max_pos = kv_[plan_.head_dev].ready() ? kv_[plan_.head_dev].config().max_ctx : 0u;
    // P4 B52: a lookup draft -- the tokens that followed the last earlier occurrence of the current suffix.
    std::vector<int32_t> look;
    // Probe first (the header's note) -- unless the repeated span is already long (kLookStrong tokens): that is a
    // copy in progress, and the round goes fast at once.
    const uint32_t look_big = std::max(s.cap, s.fast_rows);
    if (s.idx_on && !s.look_block && pos + look_big <= max_pos) {
        if (s.fast_rows && !s.look_streak) look = s.idx.draft(look_big - 1, kLookStrong);
        if (look.size() < 2) look = s.idx.draft((s.look_streak ? look_big : s.cap) - 1, q27_lookup_min());
        if (look.size() < 2) look.clear();
    }
    // An MTP draft records (h_last, token) itself. Plain and lookup steps don't.
    const bool adjacent = s.have_h && int64_t(s.h_pos) + 1 == pos;
    if (!adjacent) { s.win.n = 0; s.win.last = -2; }
    auto save_input = [&] {
        if (s.win.kc && adjacent)
            mtp_.ingest_rows(qh, s.win, s.h_last, &token, 1, int64_t(s.h_pos));
    };
    uint32_t Vr = s.V;
    if (look.empty() && s.adaptive && adjacent && !s.cooldown) {
        const uint32_t room = pos < max_pos ? max_pos - pos : 0u;
        if (room >= 2) Vr = s.policy.rows(std::min(room, s.V));
    }
    if (look.empty() && (!adjacent || pos >= max_pos || Vr > max_pos - pos || s.cooldown > 0)) {
        if (s.cooldown > 0) --s.cooldown;
        // No hidden for position pos - 1 (the first step after a prefill or a restore), or no room for a round: one
        // plain step, which exports its hidden.
        if (auto e = forward(&token, 1, pos, /*reset_kv=*/pos == 0, logits_host, nullptr, s.d_hid, nullptr); !e.empty())
            return e;
        save_input();
        qh.memcpy(s.h_last, s.d_hid, uint64_t(H) * sizeof(sycl::half)).wait();
        s.have_h = true; s.h_pos = pos;
        ++s.plain;
        return {};
    }

    // Draft V - 1 tokens from (h_last, token); verify [token, drafts] in one forward (checkpoint mode).
    if (!look.empty()) {
        Vr = 1 + uint32_t(look.size());
        s.drafted = look;
        ++s.look_rounds; s.look_rows += look.size();
    } else {
        s.drafted.clear();
        // 2026-11-21: the top token at every temperature (one-hot verify; see lane_draft), IE_QWEN35_DRAFT_SAMPLED=1 = sampled
        static const bool sampled = [] { const char* v = std::getenv("IE_QWEN35_DRAFT_SAMPLED"); return v && *v == '1'; }();
        const uint32_t Kd = Vr - 1;
        MtpHead::Win* w = s.win.kc ? &s.win : nullptr;
        if (ds && ds->temperature > 0.f && sampled)
            mtp_.draft_device_sampled(qh, s.h_last, token, /*p_base=*/0, Kd, s.drafted,
                                      ds->temperature, ds->top_k, ds->top_p, ds->min_p, ds->seed, w, int64_t(s.h_pos));
        else
            mtp_.draft_device_argmax(qh, s.h_last, token, /*p_base=*/0, Kd, s.drafted, w, int64_t(s.h_pos));
        if (s.drafted.size() != Kd) return "spec_step: unexpected draft count";
        s.mtp_ids += s.drafted.size();
    }
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        for (uint32_t l = 0; l < uint32_t(s.kvsnap[dev].size()); ++l)
            s.kvsnap[dev][l] = kv_[dev].length(l);
    s.vin[0] = token;
    for (uint32_t j = 1; j < Vr; ++j) s.vin[j] = s.drafted[j - 1];
    const bool fast = !look.empty() && Vr > s.cap;   // beyond the lookup probe cap -> prefill kernels
    std::string e;
    if (fast) {
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            if (!dn_[dev].ready()) continue;
            auto& qd = fleet_->dev(dev).queue();
            const uint64_t nl = dn_[dev].config().n_layers_linear;
            qd.memcpy(s.snap_state[dev], dn_[dev].state_ptr(), nl * dn_[dev].state_elems_per_layer() * sizeof(float));
            qd.memcpy(s.snap_conv[dev], dn_[dev].conv_state_ptr(), nl * dn_[dev].conv_elems_per_layer() * sizeof(sycl::half));
        }
        e = forward(s.vin.data(), Vr, pos, /*reset_kv=*/false, logits_host, s.d_all, s.d_hid, nullptr);
        ++s.fast_rounds;
    } else {
        spec_verify_gemv_ = true;    // sgemv T in [2, 16] -> the batched int-dot (the weights read once)
        e = forward(s.vin.data(), Vr, pos, /*reset_kv=*/false, logits_host, s.d_all, s.d_hid, &s.ckpts);
        spec_verify_gemv_ = false;
    }
    if (!e.empty()) return e;
    fleet_->dev(plan_.head_dev).d2h(logits_host, s.d_all, row_bytes);   // row 0 = this position
    s.base = pos; s.n_rows = Vr; s.next = 1;
    s.fast_round = fast;
    s.look_round = !look.empty();
    if (s.look_round) save_input();
    else if (s.adaptive) ++s.width_rounds[Vr];
    ++s.rounds; ++s.win_fwd; ++s.win_tok;
    return {};
}

namespace {
inline int32_t split_argmax_row(const sycl::half* row, uint32_t n) {
    int32_t best_i = 0; float best = float(row[0]);
    for (uint32_t i = 1; i < n; ++i) {
        const float x = float(row[i]);
        if (x > best) { best = x; best_i = int32_t(i); }
    }
    return best_i;
}
}  // namespace

std::string Qwen35SplitModel::spec_generate(const int32_t* ids, uint32_t P0,
                                            uint32_t pf_chunk, uint32_t max_new,
                                            uint32_t K, const SpecEmit& emit,
                                            double* prefill_ms_out) {
    if (!mtp_.loaded) return "spec_generate: MTP head not loaded";
    if (K < 2 || K > 16) return "spec_generate: K must be in [2,16]";
    if (P0 == 0) return "spec_generate: empty prompt";
    if (pf_chunk == 0) pf_chunk = 256;
    const uint32_t H     = cfg_.dense.hidden;
    const uint32_t vocab = cfg_.dense.vocab;
    const uint32_t V     = K;                 // verify length (tn + K-1 drafts)
    const uint32_t hd    = plan_.head_dev;
    auto& ha = fleet_->dev(hd);
    auto& qh = ha.queue();

    // Per-card per-position DeltaNet checkpoints (cards that own linear layers).
    std::vector<Qwen35SpecCheckpoint> ckpts(n_dev_);
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (dn_[dev].ready())
            if (auto e = ckpts[dev].init(fleet_->dev(dev), dn_[dev], V); !e.empty())
                return "spec ckpt dev " + std::to_string(dev) + ": " + e;

    // head_dev scratch: conditioning hidden (per chunk / per verify), all-row
    // verify logits, and the live h_last conditioning vector.
    const uint32_t hid_rows = std::max<uint32_t>(V, pf_chunk);
    auto* d_hid  = static_cast<sycl::half*>(ha.malloc(uint64_t(hid_rows) * H * sizeof(sycl::half)));
    auto* d_all  = static_cast<sycl::half*>(ha.malloc(uint64_t(V) * vocab * sizeof(sycl::half)));
    auto* h_last = static_cast<sycl::half*>(ha.malloc(uint64_t(H) * sizeof(sycl::half)));
    auto* d_targ = static_cast<int32_t*>(ha.malloc(uint64_t(V) * sizeof(int32_t)));
    auto free_scratch = [&]() {
        if (d_hid)  ha.free(d_hid);
        if (d_all)  ha.free(d_all);
        if (h_last) ha.free(h_last);
        if (d_targ) ha.free(d_targ);
    };
    if (!d_hid || !d_all || !h_last || !d_targ) { free_scratch(); return "spec scratch alloc failed"; }

    std::vector<sycl::half> row(vocab);                       // host logits (last row)

    // ---- chunked spec prefill (fresh sequence; hidden exported per chunk) ----
    const auto t_pf0 = std::chrono::steady_clock::now();
    static const bool pipeline_on = []{
        // default ON (mirrors engine prefill_to; see the 2026-08-15 A/B there).
        if (std::getenv("IE_QWEN35_NO_PIPELINE")) return false;
        const char* e = std::getenv("IE_QWEN35_PIPELINE");
        return !e || std::atoi(e) != 0;
    }();
    bool prefilled = false;
    if (pipeline_on && P0 > pf_chunk) {
        if (auto e = forward_pipelined(ids, P0, /*start_pos=*/0, /*reset_kv=*/true,
                                       pf_chunk, row.data(), h_last); e.empty())
            prefilled = true;
        else
            std::fprintf(stderr, "[spec pipeline] %s — serial prefill\n", e.c_str());
    }
    if (!prefilled) {
        uint32_t pos = 0; bool first = true;
        while (pos < P0) {
            const uint32_t n = std::min<uint32_t>(pf_chunk, P0 - pos);
            if (auto e = forward(ids + pos, n, pos, /*reset_kv=*/first, row.data(),
                                 /*all_logits=*/nullptr, /*hidden=*/d_hid,
                                 /*ckpts=*/nullptr); !e.empty()) {
                free_scratch(); return "spec prefill: " + e;
            }
            qh.memcpy(h_last, d_hid + uint64_t(n - 1) * H,
                      uint64_t(H) * sizeof(sycl::half)).wait();
            pos += n; first = false;
        }
    }
    if (prefill_ms_out)
        *prefill_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pf0).count();
    int32_t tn = split_argmax_row(row.data(), vocab);   // target token @ last prompt pos
    // IE_SPEC_DEBUG: mirror of the TP dump (differential draft debugging).
    static const bool spec_dbg = std::getenv("IE_SPEC_DEBUG") != nullptr;
    if (spec_dbg) {
        std::vector<sycl::half> hh(H);
        fleet_->dev(plan_.head_dev).d2h(hh.data(), h_last, H * sizeof(sycl::half));
        double s = 0; for (uint32_t i = 0; i < H; ++i) s += double(float(hh[i]));
        std::fprintf(stderr, "[spec-dbg split] tn=%d h_last[0..3]=%.6f %.6f %.6f %.6f sum=%.4f\n",
                     tn, float(hh[0]), float(hh[1]), float(hh[2]), float(hh[3]), s);
    }

    // ---- draft → verify(T=V, checkpoint mode) → accept → commit → emit ----
    spec_verify_gemv_ = true;   // sgemv T∈[2,16] → batched int-dot (weight read ×1)
    std::string ret;
    uint32_t emitted = 0;
    uint32_t p = P0;
    bool first_round = true, abort = false;
    static const bool prof = std::getenv("IE_QWEN35_PROFILE") != nullptr;
    static const bool tree_probe = std::getenv("IE_SPEC_TREE_PROBE") != nullptr;
    uint32_t probe_rounds = 0, probe_miss0 = 0, probe_rec = 0;
    double ms_draft = 0, ms_verify = 0, ms_rest = 0, ms_vfwd = 0;
    uint32_t prof_rounds = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms  = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::vector<int32_t> drafted, vin(V), targ(V);
    std::vector<std::vector<uint32_t>> kvsnap(n_dev_);
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        if (kv_[dev].ready()) kvsnap[dev].resize(kv_[dev].config().n_layers_full);

    while (emitted < max_new && !abort) {
        // 1. DRAFT V tokens from (h_last, tn) — the loop consumes g_1..g_{V-1}.
        drafted.clear();
        const auto t0 = now();
        static const bool host_draft = std::getenv("IE_SPEC_HOST_DRAFT") != nullptr;
        if (host_draft)
            mtp_.draft(qh, h_last, tn, /*p_base=*/0, V, drafted);
        else
            mtp_.draft_device_argmax(qh, h_last, tn, /*p_base=*/0, V, drafted);
        const auto t1 = now();
        if (drafted.size() + 1 < V) { ret = "spec: draft too short"; break; }

        // 2. VERIFY: split forward(T=V) in checkpoint mode; snapshot KV lengths.
        for (uint32_t dev = 0; dev < n_dev_; ++dev)
            for (uint32_t l = 0; l < uint32_t(kvsnap[dev].size()); ++l)
                kvsnap[dev][l] = kv_[dev].length(l);
        vin[0] = tn;
        for (uint32_t j = 1; j < V; ++j) vin[j] = drafted[j - 1];
        const auto t1f0 = now();
        if (auto e = forward(vin.data(), V, p, /*reset_kv=*/false, row.data(),
                             /*all_logits=*/d_all, /*hidden=*/d_hid, &ckpts);
            !e.empty()) { ret = "spec verify: " + e; break; }
        ms_vfwd += ms(t1f0, now());
        for (uint32_t j = 0; j < V; ++j)
            MtpHead::argmax_row_device(qh, d_all + uint64_t(j) * vocab, vocab,
                                       d_targ + j);
        fleet_->dev(plan_.head_dev).d2h(targ.data(), d_targ, uint64_t(V) * sizeof(int32_t));
        const auto t2 = now();

        uint32_t n = 0;                     // accepted drafts (g_1..g_n)
        for (uint32_t j = 1; j < V; ++j) {
            if (drafted[j - 1] == targ[j - 1]) ++n; else break;
        }
        if (tree_probe) {
            ++probe_rounds;
            if (drafted[0] != targ[0]) {
                ++probe_miss0;
                if (mtp_.top2_last == targ[0]) ++probe_rec;
            }
        }
        const int32_t bonus = targ[n];
        const uint32_t accepted = n + 1;    // verify rows kept (tn + g_1..g_n)
        if (spec_dbg && p < P0 + 8)
            std::fprintf(stderr, "[spec-dbg split] p=%u tn=%d drafted=[%d,%d] targ=[%d,%d,%d] acc=%u\n",
                         p, vin[0], V > 1 ? drafted[0] : -1, V > 2 ? drafted[1] : -1,
                         targ[0], V > 1 ? targ[1] : -1, V > 2 ? targ[2] : -1, n);

        // 3. COMMIT per-card state to p+accepted (no re-forward).
        if (accepted < V) {
            for (uint32_t dev = 0; dev < n_dev_ && !abort; ++dev) {
                if (dn_[dev].ready()) {
                    if (auto e = ckpts[dev].commit_to_n(fleet_->dev(dev).queue(),
                                                        dn_[dev], accepted); !e.empty()) {
                        ret = "spec commit dev " + std::to_string(dev) + ": " + e;
                        abort = true;
                    }
                }
                for (uint32_t l = 0; l < uint32_t(kvsnap[dev].size()); ++l)
                    kv_[dev].set_length(l, kvsnap[dev][l] + accepted);
            }
        }
        // else: all V rows accepted → per-card state already at p+V.

        // 4. EMIT committed tokens in order (first round also emits tn).
        auto do_emit = [&](int32_t id) -> bool {
            if (emitted >= max_new) return false;
            ++emitted;
            if (!emit(id)) { abort = true; return false; }
            return true;
        };
        if (!abort && first_round) { if (!do_emit(tn)) {} }
        for (uint32_t j = 0; j < n && !abort && emitted < max_new; ++j) do_emit(drafted[j]);
        if (!abort && emitted < max_new) do_emit(bonus);

        // 5. Next round: condition on the last ACCEPTED verify row's hidden.
        tn = bonus;
        qh.memcpy(h_last, d_hid + uint64_t(accepted - 1) * H,
                  uint64_t(H) * sizeof(sycl::half)).wait();
        p += accepted;
        first_round = false;
        if (prof) {
            ms_draft  += ms(t0, t1);
            ms_verify += ms(t1, t2);
            ms_rest   += ms(t2, now());
            ++prof_rounds;
        }
    }
    if (tree_probe && probe_rounds)
        std::fprintf(stderr,
            "[spec TREE-PROBE] rounds=%u miss0=%u top2-recovers=%u (%.0f%% of misses)\n",
            probe_rounds, probe_miss0, probe_rec,
            probe_miss0 ? 100.0 * probe_rec / probe_miss0 : 0.0);
    if (prof && prof_rounds)
        std::fprintf(stderr,
            "[qwen35split SPEC] rounds=%u draft %.2f ms/rd (%.2f/fwd) "
            "verify %.2f ms/rd (fwd %.2f) rest %.2f ms/rd\n",
            prof_rounds, ms_draft / prof_rounds, ms_draft / prof_rounds / V,
            ms_verify / prof_rounds, ms_vfwd / prof_rounds,
            ms_rest / prof_rounds);
    spec_verify_gemv_ = false;
    free_scratch();
    return ret;
}

}  // namespace ie
