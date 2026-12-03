// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini on one device, v0 (include/ie/raon1_gpu.hpp). The steps follow raon1_ref.cpp (and through it llama.cpp's
// raon1-mini graph) one for one; the comments name the reference step.
#include "ie/raon1_gpu.hpp"

#include "ie/allocator.hpp"
#include "ie/dequant_ref.hpp"
#include "ie/gguf.hpp"
#include "ie/kernel_profiler.hpp"
#include "ie/glm5next.hpp"   // glm5_router_logits / glm5_router_topk (sigmoid + bias selection, normalized unbiased weights)
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"
#include "ie/dp4a_native.hpp"
#include "ie/gemv_q8_soa_v2.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include "ie/qwen4_bank.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <thread>

namespace ie {

namespace {

constexpr int kMaxHc = 8;

// A matrix in its GGUF bytes on the device: N output columns of K inputs, each column col_bytes long; a 3-D bank holds
// E such [K, N] slices one after another.
struct RawW {
    const uint8_t* d = nullptr;
    DType dt = DType::kF32;
    uint32_t K = 0, N = 0;
    uint64_t col_bytes = 0;
    sycl::half* w16 = nullptr;   // the same matrix as f16 [K, N] (dense matrices, for prompt pieces), or null
    std::string name;
    // c32 streams (repack_q6_K_to_c32 / repack_q4_K_to_c32) for the one-row int-dot GEMVs: Q6_K lo, hi, sc, d;
    // Q4_K lo, sm (in sc's slot as uint16), dm (in d's slot as uint32). Null when absent.
    uint8_t* c_lo = nullptr; void* c_hi = nullptr; void* c_sc = nullptr; void* c_d = nullptr;
};

// y[N] (f16) = A[K] (f16) @ W[K, N], the slice starting at byte `off`.
std::string gemv_raw(sycl::queue& q, const sycl::half* A, const RawW& w, uint64_t off, sycl::half* y) {
    const void* W = w.d + off;
    switch (w.dt) {
        case DType::kQ4_K: gemv_q4_K(q, A, W, y, w.K, w.N); return {};
        case DType::kQ5_K: gemv_q5_K(q, A, W, y, w.K, w.N); return {};
        case DType::kQ6_K:
            // gemv_q6_K stages 16 columns of weights in SLM (16 * K/256 * 210 bytes): 158 KB at K = 12032 (the dense FFN's
            // down), past the B70's work-group SLM (UR OUT_OF_RESOURCES). Wide K goes through the A16 bank kernel instead.
            if (w.K <= 4096) { gemv_q6_K(q, A, W, y, w.K, w.N); return {}; }
            break;
        default: break;
    }
    BankQ kind;
    if (qwen4_bank_kind(w.dt, w.K, kind)) { qwen4_bank_gemv(q, kind, A, W, y, w.K, w.N); return {}; }
    return "raon1 gpu: no raw kernel for " + std::string(type_name(w.dt)) + " with K = " + std::to_string(w.K);
}

float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// A raw Q8_0 or Q5_0 matrix (column n = K/32 consecutive blocks) as f16 [K, N] row-major (gemm_fp16's B), one work-item per
// element, n fastest; false for other types. The decode is dequant_ref.hpp's element by element (the Q5_0 formula is the one
// proved equal for every input: development-runs/machx-raon-gpu-20261202/proof).
bool dequant_q8q5_to_kn(sycl::queue& q, DType dt, const uint8_t* W, sycl::half* out, uint32_t K, uint32_t N) {
    if (K % 32) return false;
    const uint32_t nb = K / 32;
    if (dt == DType::kQ8_0) {
        q.parallel_for(sycl::range<2>(K, N), [=](sycl::id<2> id) {
            const uint32_t k = uint32_t(id[0]), n = uint32_t(id[1]);
            const block_q8_0* b = reinterpret_cast<const block_q8_0*>(W) + size_t(n) * nb + k / 32;
            out[size_t(k) * N + n] = sycl::half(fp16_to_fp32(b->d) * float(b->qs[k % 32]));
        });
        return true;
    }
    if (dt == DType::kQ5_0) {
        q.parallel_for(sycl::range<2>(K, N), [=](sycl::id<2> id) {
            const uint32_t k = uint32_t(id[0]), n = uint32_t(id[1]), j = k % 32;
            const block_q5_0* b = reinterpret_cast<const block_q5_0*>(W) + size_t(n) * nb + k / 32;
            const uint32_t qh = uint32_t(b->qh[0]) | uint32_t(b->qh[1]) << 8 | uint32_t(b->qh[2]) << 16 | uint32_t(b->qh[3]) << 24;
            const int32_t x = j < 16 ? int32_t((b->qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10)) - 16
                                     : int32_t((b->qs[j - 16] >> 4) | ((qh >> (j - 16 + 12)) & 0x10)) - 16;
            out[size_t(k) * N + n] = sycl::half(float(x) * fp16_to_fp32(b->d));
        });
        return true;
    }
    return false;
}

// raon1_down_q8_grouped with NC neighbouring columns a sub-group (IE_RAON_DOWN_NC): per block, each lane takes two elements
// of each of the NC columns (NC independent loads in flight, the activation read once for all of them). Integer dots per
// lane per block, fp32 across blocks, one sub-group sum per column (the lanes' split differs from the one-column kernel's).
template <int NC>
sycl::event down_q8_cols(sycl::queue& q, bool q5, const block_q8_1x* X, const uint8_t* bank, uint64_t slot_bytes,
                         const int32_t* jobs, sycl::half* y, uint32_t y_stride, uint32_t K, uint32_t N, uint32_t P) {
    constexpr int SG = 16;
    const uint32_t nb = K / 32, bb = q5 ? 22u : 34u, NG = N / NC;
    return q.parallel_for(sycl::nd_range<1>(size_t(P) * NG * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t gi = it.get_group(0);
        const uint32_t p = uint32_t(gi / NG), n0 = uint32_t(gi % NG) * NC, l = uint32_t(it.get_local_id(0));
        const int32_t slot = jobs[3 * p + 1], cell = jobs[3 * p + 2];
        const uint8_t* col0 = bank + uint64_t(slot) * slot_bytes + (uint64_t(n0) * nb) * bb;
        const uint64_t cstride = uint64_t(nb) * bb;
        const block_q8_1x* xr = X + size_t(p) * nb;
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0;
        // 2-byte loads (blocks start on even bytes: 34 / 22 bytes, slots and columns even): Q8_0 lane l takes elements 2l
        // and 2l + 1 (one load), Q5_0 elements l and l + 16 (qs[l]) with qh as two 2-byte loads; the scale is one load.
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q8_1x& xb = xr[b];
            const float xd = xb.d;
            int32_t x0, x1;
            if (!q5) { x0 = int32_t(xb.qs[2 * l]); x1 = int32_t(xb.qs[2 * l + 1]); }
            else { x0 = int32_t(xb.qs[l]); x1 = int32_t(xb.qs[l + 16]); }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint8_t* wb = col0 + uint64_t(c) * cstride + uint64_t(b) * bb;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wb);
                int32_t w0, w1;
                if (!q5) {
                    const uint16_t pr = w16[1 + l];   // bytes 2 + 2l, 2 + 2l + 1
                    w0 = int32_t(int8_t(uint8_t(pr & 0xFF))); w1 = int32_t(int8_t(uint8_t(pr >> 8)));
                } else {
                    const uint32_t qh = uint32_t(w16[1]) | uint32_t(w16[2]) << 16;   // bytes 2..5
                    const uint8_t qv = wb[6 + l];
                    w0 = int32_t((qv & 0x0F) | (((qh >> l) << 4) & 0x10)) - 16;
                    w1 = int32_t((qv >> 4) | ((qh >> (l + 12)) & 0x10)) - 16;
                }
                acc[c] += fp16_to_fp32(w16[0]) * xd * float(w0 * x0 + w1 * x1);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float a = sycl::reduce_over_group(it.get_sub_group(), acc[c], sycl::plus<float>());
            if (l == 0) y[size_t(cell) * y_stride + n0 + c] = sycl::half(a);
        }
    });
}

}  // namespace

bool raon1_down_q8_grouped(sycl::queue& q, DType dt, const void* x_q8, const uint8_t* bank, uint64_t slot_bytes,
                           const int32_t* jobs, sycl::half* y, uint32_t y_stride, uint32_t K, uint32_t N, uint32_t P) {
    if ((dt != DType::kQ8_0 && dt != DType::kQ5_0) || K % 32) return false;
    // A sub-group per (pick, column) walks the column's blocks together: per block, lane l takes elements l and l + 16
    // (Q8_0: two 2-byte loads of neighbouring quants; Q5_0: qs[l] and its two 5th bits), so the 16 lanes read the block's
    // bytes side by side. Integer dot per lane per block, fp32 across blocks, one sub-group sum at the end.
    constexpr int SG = 16;
    const uint32_t nb = K / 32, bb = dt == DType::kQ8_0 ? 34u : 22u;
    const bool q5 = dt == DType::kQ5_0;
    const auto* X = static_cast<const block_q8_1x*>(x_q8);
    static const int nc = [] { const char* v = std::getenv("IE_RAON_DOWN_NC"); return v ? std::atoi(v) : 4; }();   // 4 columns: 1.96 -> 1.74 ms a step; 1 = one column
    if ((nc == 2 || nc == 4 || nc == 8) && N % uint32_t(nc) == 0) {
        sycl::event e2 = nc == 2 ? down_q8_cols<2>(q, q5, X, bank, slot_bytes, jobs, y, y_stride, K, N, P)
                       : nc == 4 ? down_q8_cols<4>(q, q5, X, bank, slot_bytes, jobs, y, y_stride, K, N, P)
                                 : down_q8_cols<8>(q, q5, X, bank, slot_bytes, jobs, y, y_stride, K, N, P);
        if (g_profiler) g_profiler->push("raon down q8 grouped", e2, q);
        return true;
    }
    auto e = q.parallel_for(sycl::nd_range<1>(size_t(P) * N * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t gi = it.get_group(0);
        const uint32_t p = uint32_t(gi / N), n = uint32_t(gi % N), l = uint32_t(it.get_local_id(0));
        const int32_t slot = jobs[3 * p + 1], cell = jobs[3 * p + 2];   // pick p reads activation row p (the bank kernels' rule)
        const uint8_t* col = bank + uint64_t(slot) * slot_bytes + (uint64_t(n) * nb) * bb;
        const block_q8_1x* xr = X + size_t(p) * nb;
        float acc = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* wb = col + uint64_t(b) * bb;
            const block_q8_1x& xb = xr[b];
            int32_t w0, w1;   // the weights of elements l and l + 16
            if (!q5) {
                w0 = int32_t(int8_t(wb[2 + l])); w1 = int32_t(int8_t(wb[2 + 16 + l]));
            } else {
                const uint32_t qh = uint32_t(wb[2]) | uint32_t(wb[3]) << 8 | uint32_t(wb[4]) << 16 | uint32_t(wb[5]) << 24;
                const uint8_t qv = wb[6 + l];
                w0 = int32_t((qv & 0x0F) | (((qh >> l) << 4) & 0x10)) - 16;
                w1 = int32_t((qv >> 4) | ((qh >> (l + 12)) & 0x10)) - 16;
            }
            const int32_t dot = w0 * int32_t(xb.qs[l]) + w1 * int32_t(xb.qs[l + 16]);
            acc += fp16_to_fp32(uint16_t(wb[0] | (wb[1] << 8))) * xb.d * float(dot);
        }
        acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
        if (l == 0) y[size_t(cell) * y_stride + n] = sycl::half(acc);
    });
    if (g_profiler) g_profiler->push("raon down q8 grouped", e, q);
    return true;
}

// ---- the routed experts' down projection with separate quants and scales (IE_RAON_DOWN_SOA) -----------------------------
// Per expert slot, the same bytes reordered: Q8_0 = qs [N][K] int8, then d [N][K/32] f16; Q5_0 = qs [N][K/32][16] nibbles,
// then qh [N][K/32] u32, then d [N][K/32] f16. Columns stay in order; every word load below is 4-byte aligned (N % 4 == 0,
// K % 32 == 0, slots of N * K/32 * bb bytes).
bool raon1_down_soa_reorder(sycl::queue& q, DType dt, uint8_t* bank, uint64_t slot_bytes, uint32_t K, uint32_t N, uint32_t E) {
    if ((dt != DType::kQ8_0 && dt != DType::kQ5_0) || K % 32 || N % 4) return false;
    const uint32_t nb = K / 32, bb = dt == DType::kQ8_0 ? 34u : 22u;
    if (slot_bytes != uint64_t(N) * nb * bb) return false;
    uint8_t* tmp = sycl::malloc_device<uint8_t>(slot_bytes, q);
    if (!tmp) return false;
    const bool q5 = dt == DType::kQ5_0;
    for (uint32_t e = 0; e < E; ++e) {
        uint8_t* slot = bank + uint64_t(e) * slot_bytes;
        q.memcpy(tmp, slot, slot_bytes);
        q.parallel_for(sycl::range<2>(N, nb), [=](sycl::id<2> id) {
            const uint32_t n = uint32_t(id[0]), b = uint32_t(id[1]);
            const uint8_t* src = tmp + (uint64_t(n) * nb + b) * bb;
            const uint16_t d = uint16_t(src[0] | (src[1] << 8));
            if (!q5) {
                for (uint32_t j = 0; j < 32; ++j) slot[uint64_t(n) * K + b * 32 + j] = src[2 + j];
                reinterpret_cast<uint16_t*>(slot + uint64_t(N) * K)[uint64_t(n) * nb + b] = d;
            } else {
                for (uint32_t j = 0; j < 16; ++j) slot[(uint64_t(n) * nb + b) * 16 + j] = src[6 + j];
                reinterpret_cast<uint32_t*>(slot + uint64_t(N) * nb * 16)[uint64_t(n) * nb + b] =
                    uint32_t(src[2]) | uint32_t(src[3]) << 8 | uint32_t(src[4]) << 16 | uint32_t(src[5]) << 24;
                reinterpret_cast<uint16_t*>(slot + uint64_t(N) * nb * 20)[uint64_t(n) * nb + b] = d;
            }
        });
    }
    q.wait();
    sycl::free(tmp, q);
    return true;
}

namespace {
// 4 bits t -> bit 4 of bytes 0..3 (the Q5_0 fifth bits of 4 neighbouring quants)
inline uint32_t spread4(uint32_t t) { return ((t & 1u) << 4) | ((t & 2u) << 11) | ((t & 4u) << 18) | ((t & 8u) << 25); }

template <int NC, bool Q5>
sycl::event down_soa_cols(sycl::queue& q, const block_q8_1x* X, const uint8_t* bank, uint64_t slot_bytes, const int32_t* jobs,
                          sycl::half* y, uint32_t y_stride, uint32_t K, uint32_t N, uint32_t P) {
    constexpr int SG = 16;
    const uint32_t nb = K / 32, NG = N / NC, KW = Q5 ? nb * 4 : K / 4;   // words a column (Q5_0: of the nibbles)
    return q.parallel_for(sycl::nd_range<1>(size_t(P) * NG * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const size_t gi = it.get_group(0);
        const uint32_t p = uint32_t(gi / NG), n0 = uint32_t(gi % NG) * NC, l = uint32_t(it.get_local_id(0));
        const int32_t slot = jobs[3 * p + 1], cell = jobs[3 * p + 2];
        const uint8_t* base = bank + uint64_t(slot) * slot_bytes;
        const uint32_t* qsw = reinterpret_cast<const uint32_t*>(base);
        const uint16_t* dd = reinterpret_cast<const uint16_t*>(base + (Q5 ? uint64_t(N) * nb * 20 : uint64_t(N) * K));
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(base + uint64_t(N) * nb * 16);
        const block_q8_1x* xr = X + size_t(p) * nb;
        float acc[NC];
        for (int c = 0; c < NC; ++c) acc[c] = 0;
        for (uint32_t w = l; w < KW; w += SG) {
            if constexpr (!Q5) {
                const uint32_t b = w >> 3;
                const block_q8_1x& xb = xr[b];
                const uint32_t xw = reinterpret_cast<const uint32_t*>(xb.qs)[w & 7];
                const float xd = xb.d;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint32_t col = n0 + uint32_t(c);
                    const int32_t dot = dp4a_ss_native(qsw[size_t(col) * KW + w], xw, 0);
                    acc[c] += fp16_to_fp32(dd[size_t(col) * nb + b]) * xd * float(dot);
                }
            } else {
                const uint32_t b = w >> 2, m = w & 3;
                const block_q8_1x& xb = xr[b];
                const uint32_t xlo = reinterpret_cast<const uint32_t*>(xb.qs)[m], xhi = reinterpret_cast<const uint32_t*>(xb.qs)[4 + m];
                const int32_t sx = dp4a_ss_native(0x01010101u, xlo, dp4a_ss_native(0x01010101u, xhi, 0));
                const float xd = xb.d;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint32_t col = n0 + uint32_t(c);
                    const uint32_t qw = qsw[size_t(col) * KW + w], h = qh[size_t(col) * nb + b];
                    const uint32_t vlo = (qw & 0x0F0F0F0Fu) | spread4((h >> (4 * m)) & 0xFu);
                    const uint32_t vhi = ((qw >> 4) & 0x0F0F0F0Fu) | spread4((h >> (16 + 4 * m)) & 0xFu);
                    const int32_t dot = dp4a_ss_native(vlo, xlo, dp4a_ss_native(vhi, xhi, 0)) - 16 * sx;   // quants 0..31, minus 16
                    acc[c] += fp16_to_fp32(dd[size_t(col) * nb + b]) * xd * float(dot);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float a = sycl::reduce_over_group(it.get_sub_group(), acc[c], sycl::plus<float>());
            if (l == 0) y[size_t(cell) * y_stride + n0 + c] = sycl::half(a);
        }
    });
}
}  // namespace

bool raon1_down_soa_grouped(sycl::queue& q, DType dt, const void* x_q8, const uint8_t* bank, uint64_t slot_bytes,
                            const int32_t* jobs, sycl::half* y, uint32_t y_stride, uint32_t K, uint32_t N, uint32_t P) {
    if ((dt != DType::kQ8_0 && dt != DType::kQ5_0) || K % 32 || N % 4) return false;
    const auto* X = static_cast<const block_q8_1x*>(x_q8);
    sycl::event e = dt == DType::kQ8_0 ? down_soa_cols<4, false>(q, X, bank, slot_bytes, jobs, y, y_stride, K, N, P)
                                       : down_soa_cols<4, true>(q, X, bank, slot_bytes, jobs, y, y_stride, K, N, P);
    if (g_profiler) g_profiler->push("raon down soa", e, q);
    return true;
}

bool raon1_down_soa_to_kn(sycl::queue& q, DType dt, const uint8_t* slot, sycl::half* out, uint32_t K, uint32_t N) {
    if ((dt != DType::kQ8_0 && dt != DType::kQ5_0) || K % 32 || N % 4) return false;
    const uint32_t nb = K / 32;
    if (dt == DType::kQ8_0) {
        const uint16_t* dd = reinterpret_cast<const uint16_t*>(slot + uint64_t(N) * K);
        q.parallel_for(sycl::range<2>(K, N), [=](sycl::id<2> id) {
            const uint32_t k = uint32_t(id[0]), n = uint32_t(id[1]);
            out[size_t(k) * N + n] = sycl::half(fp16_to_fp32(dd[size_t(n) * nb + k / 32]) * float(int8_t(slot[size_t(n) * K + k])));
        });
    } else {
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(slot + uint64_t(N) * nb * 16);
        const uint16_t* dd = reinterpret_cast<const uint16_t*>(slot + uint64_t(N) * nb * 20);
        q.parallel_for(sycl::range<2>(K, N), [=](sycl::id<2> id) {
            const uint32_t k = uint32_t(id[0]), n = uint32_t(id[1]), b = k / 32, j = k % 32;
            const uint8_t qb = slot[(size_t(n) * nb + b) * 16 + (j % 16)];
            const uint32_t nib = j < 16 ? (qb & 0x0Fu) : (qb >> 4), hb = (qh[size_t(n) * nb + b] >> j) & 1u;
            out[size_t(k) * N + n] = sycl::half(fp16_to_fp32(dd[size_t(n) * nb + b]) * float(int32_t(nib | (hb << 4)) - 16));
        });
    }
    return true;
}

// ---- the routed experts' down projection for prompt pieces on f16 DPAS, over the reordered (separate quants / scales) slots --
// qwen4_bank_dpas.cpp's tiles_down_f16d_q8_0 with the B stage reading raon1_down_soa_reorder's layout: one sub-group per (job,
// 16-column tile); per 32-block the 16 columns' quants as f16 (Q8_0: q; Q5_0: (nibble | fifth bit << 4) - 16; exact in f16) in
// SLM (double-buffered by block parity, one barrier a block), A = the job's f16 rows straight from global, two 8x16x16 f16 dpas
// per 8-row group into fp32, d_b applied per block in fp32, block-ascending per output. No activation quantization (A16).
// x needs 15 rows of slack past the last job's rows (an 8-row A tile is loaded whole). N % 16 == 0, K % 32 == 0.
bool raon1_down_soa_f16d_tiles(sycl::queue& q, DType dt, const sycl::half* x, const uint8_t* bank, uint64_t slot_bytes,
                               const int32_t* jobs, sycl::half* y, uint32_t K, uint32_t N, uint32_t J) {
    namespace mat = sycl::ext::oneapi::experimental::matrix;
    namespace imat = sycl::ext::intel::experimental::matrix;
    if ((dt != DType::kQ8_0 && dt != DType::kQ5_0) || K % 32 || N % 16 || J == 0) return false;
    constexpr int SG = 16, TM = 8, TN = 16, TKF = 16;
    const uint32_t nb = K / 32, n_tiles = N / TN;
    const bool q5 = dt == DType::kQ5_0;
    auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sBt(2 * 32 * TN, h);
        h.parallel_for(sycl::nd_range<2>({uint64_t(J), uint64_t(n_tiles) * SG}, {1, SG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const uint32_t j = uint32_t(it.get_group(0)), nt = uint32_t(it.get_group(1)), lane = uint32_t(it.get_local_id(1));
            const int32_t xbase = jobs[4 * j + 0], rows = jobs[4 * j + 1], slot = jobs[4 * j + 2], ybase = jobs[4 * j + 3];
            const uint32_t n = nt * TN + lane, mg = (uint32_t(rows) + TM - 1) / TM;
            const uint8_t* base = bank + uint64_t(slot) * slot_bytes;
            const uint32_t* qw8 = reinterpret_cast<const uint32_t*>(base) + uint64_t(n) * (K / 4);                  // Q8_0 quants
            const uint32_t* qw5 = reinterpret_cast<const uint32_t*>(base) + uint64_t(n) * nb * 4;                   // Q5_0 nibbles
            const uint32_t* qh5 = reinterpret_cast<const uint32_t*>(base + uint64_t(N) * nb * 16) + uint64_t(n) * nb;
            const uint16_t* dd = reinterpret_cast<const uint16_t*>(base + (q5 ? uint64_t(N) * nb * 20 : uint64_t(N) * K)) + uint64_t(n) * nb;
            const sycl::half* Ag = x + uint64_t(xbase) * K;
            float facc[2][TM];
            for (int g = 0; g < 2; ++g)
                for (int r = 0; r < TM; ++r) facc[g][r] = 0.f;
            int rowmap[TM]; bool have_map = false;
            for (int r = 0; r < TM; ++r) rowmap[r] = r;
            sycl::half* sB0 = &sBt.get_multi_ptr<sycl::access::decorated::no>()[0];
            for (uint32_t b = 0; b < nb; ++b) {
                sycl::half* sBb = sB0 + (b & 1u) * 32 * TN;
                if (!q5) {
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t v = qw8[b * 8 + uint32_t(w)];
#pragma unroll
                        for (int i = 0; i < 4; ++i) sBb[uint32_t(4 * w + i) * TN + lane] = sycl::half(float(int8_t(uint8_t(v >> (8 * i)))));
                    }
                } else {
                    const uint32_t hb = qh5[b];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t v = qw5[b * 4 + uint32_t(w)];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t e0 = uint32_t(4 * w + i), byte = (v >> (8 * i)) & 0xFFu;
                            sBb[e0 * TN + lane] = sycl::half(float(int32_t((byte & 0x0Fu) | (((hb >> e0) & 1u) << 4)) - 16));
                            sBb[(e0 + 16) * TN + lane] = sycl::half(float(int32_t((byte >> 4) | (((hb >> (e0 + 16)) & 1u) << 4)) - 16));
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float d_b = fp16_to_fp32(dd[b]);
                auto bl = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sBb);
                for (uint32_t g = 0; g < mg; ++g) {
                    mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, TM, TN> C;
                    mat::joint_matrix_fill(sg, C, 0.f);
#pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, TKF, TN, mat::layout::row_major> B;
                        mat::joint_matrix_load(sg, B, bl + kt * TKF * TN, TN);
                        mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, TM, TKF, mat::layout::row_major> A;
                        mat::joint_matrix_load(sg, A,
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                const_cast<sycl::half*>(Ag + uint64_t(g) * TM * K + b * 32 + kt * TKF)), K);
                        mat::joint_matrix_mad(sg, C, A, B, C);
                    }
                    int idx = 0;
                    imat::joint_matrix_apply(sg, C, [&](float& v, size_t r2, size_t c2) {
                        (void)c2;
                        if (!have_map && g == 0) rowmap[idx] = int(r2);
                        facc[g][idx] += d_b * v;
                        ++idx;
                    });
                }
                have_map = true;
            }
            if (n < N)
                for (uint32_t g = 0; g < mg; ++g)
                    for (int i = 0; i < TM; ++i) {
                        const int r2 = rowmap[i] + int(g) * TM;
                        if (r2 < rows) y[uint64_t(ybase + r2) * N + n] = sycl::half(facc[g][i]);
                    }
        });
    });
    if (g_profiler) g_profiler->push("raon down soa f16d", e, q);
    return true;
}

struct Raon1Gpu::Impl {
    DeviceAllocator* alloc = nullptr;
    const GgufReader* g = nullptr;
    Raon1Config c;
    uint32_t n_run = 0, max_ctx = 0, pos = 0;
    uint32_t l0 = 0;   // the first model layer this object runs (a stage of a split: layers [l0, l0 + n_run))
    bool has_head() const { return l0 + n_run == c.n_layer; }
    uint64_t bytes = 0;
    std::vector<void*> owned;

    struct Layer {
        // vectors (f32)
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        float *hc_base[2] = {}, *hc_scale[2] = {}, *hc_fn[2] = {};   // [0] attention, [1] FFN; fn f32 [hm][hc*H]
        // RDA
        RawW wq, wk, wv, wg, wo;
        float *conv[3] = {}, *f_a = nullptr, *f_b = nullptr, *beta = nullptr, *rda = nullptr, *brda = nullptr, *A = nullptr, *dtb = nullptr, *onorm = nullptr;
        uint16_t *f_a16 = nullptr, *f_b16 = nullptr, *brda16 = nullptr;   // the same as BF16 bits (the file's type; matvec_bf16)
        float *conv_state = nullptr;   // [3][conv_k - 1][d_inner]
        float *S = nullptr;            // [n_head][128][128]
        // MLA
        RawW q_a, q_b, kv_a, gate;
        float *q_a_norm = nullptr, *kv_a_norm = nullptr, *k_b = nullptr, *v_b = nullptr;   // k_b [nh][R][nope], v_b [nh][dv][R]
        sycl::half *kbT = nullptr, *vbT = nullptr;   // f16 per head: k_b^T [nh][nope][R], v_b^T [nh][R][dv] (prompt pieces' GEMMs)
        sycl::half* cache = nullptr;   // [max_ctx][R + rope], f16 (llama.cpp's f16 K cache; half the bytes of f32)
        // FFN
        RawW up, gt, down;             // dense
        float *gate_inp = nullptr, *probs_b = nullptr, *steer = nullptr;
        RawW gate_e, up_e, down_e, gate_s, up_s, down_s;
        bool down_soa = false;   // down_e reordered to separate quants / scales (raon1_down_soa_*): only those kernels read it
    };
    std::vector<Layer> L;
    RawW output;
    float* out_norm = nullptr;

    // scratch
    float *inp = nullptr, *x = nullptr, *branch = nullptr, *post = nullptr, *comb = nullptr;
    sycl::half *x16 = nullptr, *h16 = nullptr, *y16 = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *g1 = nullptr, *g2 = nullptr, *o = nullptr, *tmp = nullptr, *tmp2 = nullptr;
    float *bt = nullptr, *dl = nullptr, *ql = nullptr, *ol = nullptr, *sc = nullptr, *rl = nullptr, *tw = nullptr, *ye = nullptr;
    int32_t* ti = nullptr;
    sycl::half *amega = nullptr, *gg16 = nullptr, *uu16 = nullptr, *hh16 = nullptr, *dd16 = nullptr;   // the grouped MoE
    int32_t *jobs = nullptr, *prow = nullptr, *ptok = nullptr;
    float* pw = nullptr;
    // The down projection of prompt pieces (IE_RAON_DOWN_F16, default on, pieces of kDownF16MinT+ tokens): each used expert's
    // down decoded once to f16 [F][H] (slot = expert id; 0.7 GB, allocated on first use), then one gemm_fp16 per expert.
    // Measured (1,470 tokens): the bank kernel takes 1.20 s (it decodes per row); f16 decode + per-expert GEMMs ~0.4 s.
    sycl::half* edn16 = nullptr;
    float* ed32 = nullptr;
    const bool down_f16 = [] { const char* v = std::getenv("IE_RAON_DOWN_F16"); return !(v && *v == '0'); }();
    static constexpr uint32_t kDownF16MinT = 32;
    // MLA as GEMMs for prompt pieces: K^T [576][ctx_pad], V [ctx_pad][512], Q [rows][576] (f16); scores / probabilities for
    // att_rows rows at a time: as many as keep the f32 scores at ~256 MB (16 .. 4096, a multiple of 16)
    uint32_t att_rows = 4096;
    sycl::half *att_kt = nullptr, *att_v = nullptr, *att_q = nullptr, *att_p = nullptr;
    float* att_s = nullptr;
    uint32_t ctx_pad = 0;
    // One-token MLA attention as flash decoding (IE_RAON_FLASH_DEC, default on): the old one-token kernel gave every head its
    // own pass over the whole latent cache (40 passes; 6.9 tok/s at 32K tokens). Kernel A: a work-group per chunk of
    // positions (<= kFdChunks chunks, whole 32-position sub-chunks) loads each sub-chunk into SLM once and runs all heads
    // (scores, online softmax, the weighted latents); kernel B merges the chunks per head.
    static constexpr uint32_t kFdChunks = 512, kFdHeads = 40;
    static constexpr uint32_t kFdMinPos = 256;   // up to this many positions the per-head kernel is cheaper (measured ~3 % at 12)   // Raon-1 mini's 40 heads; other counts use the old kernel
    float *fd_m = nullptr, *fd_l = nullptr, *fd_o = nullptr;   // [chunk][64]; [chunk][64][512]
    const bool flash_dec = [] { const char* v = std::getenv("IE_RAON_FLASH_DEC"); return !(v && *v == '0'); }();
    // Flash decoding's kernel A on the XMX units (IE_RAON_FD_XMX=0: the vector kernel) -- a work-group per chunk of whole 64-key
    // blocks (at most kFdxChunks chunks), all 40 heads padded to 48: per block S^T = Kblk . Q^T over 576 dims, the online
    // softmax, O += P . Vblk over the 512 latent dims (the prompt flash pass's tile body, with "key < the chunk's end" as the
    // mask); the partials go to kernel B as before. The chunk rule is computed on the card (graphs).
    const bool fd_xmx = [] { const char* v = std::getenv("IE_RAON_FD_XMX"); return !(v && *v == '0'); }();   // 32K decode 37.7 -> 62.0 tok/s
    static constexpr uint32_t kFdxChunks = 256;
    sycl::half* abs_a = nullptr;   // [nh][maxT][<= R] per-head GEMM inputs (rows padded: gemm_fp16's tile overrun stays in a head's slab)
    float* abs_c = nullptr;        // [nh][maxT][<= R] outputs
    uint32_t maxT = 0;
    // IE_RAON_PROF=1: wait after each step and add its wall time (the waits cost a little; for finding where time goes)
    const bool prof = [] { const char* v = std::getenv("IE_RAON_PROF"); return v && *v == '1'; }();
    std::map<std::string, double> prof_ms;
    uint32_t prof_dec_n = 0;
    // IE_RAON_CHECK=1: wait after each step so an asynchronous device error names its step (off: launch errors are still
    // thrown at submission; a wait per step costs ~75 host round trips a decode step)
    const bool check_each = [] { const char* v = std::getenv("IE_RAON_CHECK"); return v && *v == '1'; }();
    void check() { if (check_each) Q().wait_and_throw(); }
    // One-token steps (IE_RAON_GRAPH=0 turns it off) replay a recorded SYCL command graph of the layers and the head, one
    // graph per (attention kernel, effort alpha, head); the position is read from d_pos on the card, so the graph stays valid
    // from step to step. Recorded again after the scratch grows (new buffers). Off with per-layer dumps, IE_RAON_PROF,
    // IE_RAON_CHECK and the kernel profiler (they wait or time single launches).
    const bool graph_on = [] { const char* v = std::getenv("IE_RAON_GRAPH"); return !(v && *v == '0'); }();   // 80.2 -> 82.4 tok/s
    bool recording = false;        // the step is being recorded: flash decoding launches its whole grid
    int32_t* d_pos = nullptr;      // [1] the step's first position
    float* lg_all = nullptr;       // [vocab] the logits as f32 (one copy to the host)
    uint32_t scratch_gen = 0, graph_gen = 0;
    std::map<std::tuple<bool, float, bool, uint32_t>, sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> graphs;
    std::map<std::tuple<bool, float, bool, uint32_t>, uint32_t> graph_seen;   // a key is recorded on its second step (llama.cpp's warm-up:
                                                                    // first-call setup runs outside the recording)
    std::chrono::steady_clock::time_point prof_t;
    void tick(const char* what) {
        if (!prof) return;
        Q().wait();
        const auto now = std::chrono::steady_clock::now();
        prof_ms[what] += std::chrono::duration<double, std::milli>(now - prof_t).count();
        prof_t = now;
    }

    ~Impl() { free_all(); }
    void free_all() {
        if (!alloc) return;
        alloc->queue().wait();
        for (void* p : owned) alloc->free(p);
        owned.clear();
        bytes = 0;
    }
    template <class T> T* dev(size_t n) {
        void* p = alloc->malloc(n * sizeof(T));
        if (!p) return nullptr;
        owned.push_back(p);
        bytes += n * sizeof(T);
        return static_cast<T*>(p);
    }
    sycl::queue& Q() { return alloc->queue(); }
    void drop(void* p, uint64_t nbytes) {   // free one of our buffers now
        if (!p) return;
        auto it = std::find(owned.begin(), owned.end(), p);
        if (it == owned.end()) return;
        Q().wait();
        alloc->free(p); owned.erase(it); bytes -= nbytes;
    }
    // f32 values that are BF16 numbers -> their BF16 bits (the top half: exact for them)
    uint16_t* to_bf16(const float* a, uint64_t n) {
        uint16_t* b = dev<uint16_t>(n);
        if (!b) return nullptr;
        Q().parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { b[i] = uint16_t(sycl::bit_cast<uint32_t>(a[i]) >> 16); }).wait();
        return b;
    }
    // The RDA layers' small BF16 matrices (f_a, f_b, beta + write gate) with matvec_bf16 (IE_RAON_BF16_MV=0: f32 + matvec)
    const bool bf16_mv = [] { const char* v = std::getenv("IE_RAON_BF16_MV"); return !(v && *v == '0'); }();
    // Every Raon kernel goes through these so KernelProfiler (IE_QUEUE_PROFILING=1 + g_profiler) sees it by name.
    template <class R, class K> sycl::event pf(const char* name, R r, K k) {
        sycl::event e = Q().parallel_for(r, k);
        if (g_profiler) g_profiler->push(name, e, Q());
        return e;
    }
    template <class C> sycl::event sb(const char* name, C cgf) {
        sycl::event e = Q().submit(cgf);
        if (g_profiler) g_profiler->push(name, e, Q());
        return e;
    }
    template <class K> sycl::event st(const char* name, K k) {
        sycl::event e = Q().single_task(k);
        if (g_profiler) g_profiler->push(name, e, Q());
        return e;
    }

    static std::string host_f32(const GgufTensorInfo* t, std::vector<float>& h) {
        uint64_t n = 1;
        for (uint32_t i = 0; i < t->n_dims; ++i) n *= t->shape[i];
        h.resize(n);
        switch (t->dtype) {
            case DType::kF32: std::memcpy(h.data(), t->data, n * 4); break;
            case DType::kBF16: for (uint64_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, t->data + 2 * i, 2); const uint32_t u = uint32_t(b) << 16; std::memcpy(&h[i], &u, 4); } break;
            case DType::kF16: for (uint64_t i = 0; i < n; ++i) { uint16_t b; std::memcpy(&b, t->data + 2 * i, 2); h[i] = fp16_to_fp32(b); } break;
            case DType::kQ8_0: ref::dequant_q8_0_buffer(t->data, n, h.data()); break;
            case DType::kQ6_K: ref::dequant_q6_K_buffer(t->data, n, h.data()); break;
            case DType::kQ4_K: ref::dequant_q4_K_buffer(t->data, n, h.data()); break;
            case DType::kQ5_0: ref::dequant_q5_0_buffer(t->data, n, h.data()); break;
            default: return "raon1 gpu: " + std::string(t->name) + " is " + std::string(type_name(t->dtype)) + " (no host decoder)";
        }
        return {};
    }
    // A tensor as f32 on the device (dequantized on the host).
    std::string up_f32(const std::string& name, float*& out) {
        const GgufTensorInfo* t = g->find_tensor(name);
        if (!t) return "raon1 gpu: missing " + name;
        std::vector<float> h;
        if (auto e = host_f32(t, h); !e.empty()) return e;
        const uint64_t n = h.size();
        out = dev<float>(n);
        if (!out) return "raon1 gpu: out of device memory at " + name;
        alloc->h2d(out, h.data(), n * 4);
        return {};
    }
    // A matrix kept in its GGUF bytes.
    std::string up_raw(const std::string& name, RawW& w, uint8_t* into = nullptr) {
        const GgufTensorInfo* t = g->find_tensor(name);
        if (!t) return "raon1 gpu: missing " + name;
        uint64_t cols = 1;
        for (uint32_t i = 1; i < t->n_dims; ++i) cols *= t->shape[i];
        w.dt = t->dtype;
        w.K = uint32_t(t->shape[0]);
        w.N = uint32_t(t->shape[1]);
        w.col_bytes = t->nbytes / cols;
        w.name = name;
        uint8_t* d = into ? into : dev<uint8_t>(t->nbytes);
        if (!d) return "raon1 gpu: out of device memory at " + name;
        alloc->h2d(d, t->data, t->nbytes);
        w.d = d;
        return {};
    }

    // IE_RAON_F16_DENSE (default on; 0 = off): the dense matrices (not the experts, not the head) also as f16 [K, N] on the
    // card (~3.4 GB for Raon-1 mini) for prompt pieces: one gemm_fp16 instead of 16-row XMX calls that re-decode the weight.
    const bool dense_f16 = [] { const char* v = std::getenv("IE_RAON_F16_DENSE"); return !(v && *v == '0'); }();
    // IE_RAON_C32 (default on; 0 = off): the dense Q6_K / Q4_K matrices and the head also as c32 streams for one-row
    // steps: quantize_q8_1 + gemv_q6k_c32_q8 / gemv_q4k_c32_q8 (W6A8 / W4A8, the dense models' default) instead of the
    // A16 gemv_q6_K / gemv_q4_K, which a profile put at 3-4x their weight read at one row.
    const bool use_c32 = [] { const char* v = std::getenv("IE_RAON_C32"); return !(v && *v == '0'); }();
    void* q8buf = nullptr;   // one row of quantize_q8_1 output, for the widest K
    // one-token experts (IE_RAON_EXPERT_GEMV, default on): the step's activation as block_q8_1x for gemv_q4_K_q8_grouped_dual
    void* eq8 = nullptr;
    void* dq8 = nullptr;   // the picks' SiTU rows as block_q8_1x (raon1_down_q8_grouped)
    const bool down_q8 = [] { const char* v = std::getenv("IE_RAON_DOWN_Q8"); return !(v && *v == '0'); }();
    const bool expert_gemv = [] { const char* v = std::getenv("IE_RAON_EXPERT_GEMV"); return !(v && *v == '0'); }();
    // The down experts reordered in place at load (same bytes) for 4-byte loads (IE_RAON_DOWN_SOA=0: the GGUF blocks as they
    // are). Decode 89.7 -> 97.8 tok/s; pieces of 2..31 tokens then take the down projection W8A8 like decode.
    const bool down_soa_on = [] { const char* v = std::getenv("IE_RAON_DOWN_SOA"); return !(v && *v == '0'); }();
    // Prompt pieces' expert gate + up with gemv_q4_K_q8d_grouped_tiles (int8 DPAS, one 8x16x32 dpas per Q4_K sub-block, W4A8;
    // the Qwen4exp prompt kernel) instead of the f16 XMX GEMM, same job table: prompt 839 -> 1,225 tok/s at 1,470 tokens.
    // IE_RAON_GATEUP_DPAS=0: the f16 XMX GEMM.
    const bool gateup_dpas = [] { const char* v = std::getenv("IE_RAON_GATEUP_DPAS"); return !(v && *v == '0'); }();
    void* aq8s = nullptr;   // the gathered rows (amega) as block_q8_1s (48 B blocks)
    // Prompt pieces' expert down (reordered slots) with raon1_down_soa_f16d_tiles (f16 DPAS, A16) over the job table instead of
    // the f16 decode + one gemm_fp16 per expert (>= 32 tokens) / the W8A8 rows kernel (< 32): prompt 1,222 -> 1,410 tok/s at
    // 1,470 tokens, 476 -> 716 at 31.8K. IE_RAON_DOWN_DPAS=0: the old paths.
    const bool down_dpas = [] { const char* v = std::getenv("IE_RAON_DOWN_DPAS"); return !(v && *v == '0'); }();
    void* dq8T = nullptr;      // prompt pieces below kDownF16MinT: the picks' SiTU rows as block_q8_1x (soa down)
    int32_t* jobs3 = nullptr;  // ... and their jobs {row, slot, cell}
    std::string make_c32_copies() {
        std::vector<RawW*> ws;
        for (auto& y : L)
            for (RawW* w : {&y.wq, &y.wk, &y.wv, &y.wg, &y.wo, &y.q_a, &y.q_b, &y.kv_a, &y.gate, &y.gt, &y.up, &y.down, &y.gate_s, &y.up_s, &y.down_s})
                if (w->d && (((w->dt == DType::kQ6_K || w->dt == DType::kQ4_K) && w->K % 256 == 0) || (w->dt == DType::kQ8_0 && w->K % 64 == 0)))
                    ws.push_back(w);
        if (output.d && output.dt == DType::kQ6_K) ws.push_back(&output);
        uint32_t kmax = 0;
        for (RawW* w : ws) {
            const GgufTensorInfo* t = g->find_tensor(w->name);
            if (!t) return "raon1 gpu: missing " + w->name;
            const uint64_t K = w->K, N = w->N;
            kmax = std::max(kmax, w->K);
            if (w->dt == DType::kQ8_0) {   // SoA: qs [N][K] int8, d [N][K/32] fp16 (gemv_q8_0_soa_q8_v2's layout)
                const uint64_t bpc = K / 32;
                const auto* blocks = reinterpret_cast<const block_q8_0*>(t->data);
                std::vector<int8_t> qs(N * K); std::vector<uint16_t> dd(N * bpc);
                for (uint64_t n = 0; n < N; ++n)
                    for (uint64_t b = 0; b < bpc; ++b) {
                        const block_q8_0& blk = blocks[n * bpc + b];
                        dd[n * bpc + b] = blk.d;
                        for (int i = 0; i < 32; ++i) qs[n * K + b * 32 + i] = blk.qs[i];
                    }
                w->c_lo = reinterpret_cast<uint8_t*>(dev<int8_t>(qs.size())); w->c_d = dev<uint16_t>(dd.size());
                if (!w->c_lo || !w->c_d) return "raon1 gpu: out of device memory (Q8_0 SoA; IE_RAON_C32=0 runs without)";
                alloc->h2d(w->c_lo, qs.data(), qs.size()); alloc->h2d(w->c_d, dd.data(), dd.size() * 2);
            } else if (w->dt == DType::kQ6_K) {
                std::vector<uint8_t> lo(N * K / 2), hi(N * K / 4); std::vector<int8_t> sc(N * K / 16); std::vector<uint16_t> d(N * K / 256);
                repack_q6_K_to_c32(t->data, w->K, w->N, lo.data(), hi.data(), sc.data(), d.data());
                w->c_lo = dev<uint8_t>(lo.size()); w->c_hi = dev<uint8_t>(hi.size()); w->c_sc = dev<int8_t>(sc.size()); w->c_d = dev<uint16_t>(d.size());
                if (!w->c_lo || !w->c_hi || !w->c_sc || !w->c_d) return "raon1 gpu: out of device memory (c32; IE_RAON_C32=0 runs without)";
                alloc->h2d(w->c_lo, lo.data(), lo.size()); alloc->h2d(w->c_hi, hi.data(), hi.size());
                alloc->h2d(w->c_sc, sc.data(), sc.size()); alloc->h2d(w->c_d, d.data(), d.size() * 2);
            } else {
                std::vector<uint8_t> lo(N * K / 2); std::vector<uint16_t> sm(N * K / 32); std::vector<uint32_t> dm(N * K / 256);
                repack_q4_K_to_c32(t->data, w->K, w->N, lo.data(), sm.data(), dm.data());
                w->c_lo = dev<uint8_t>(lo.size()); w->c_sc = dev<uint16_t>(sm.size()); w->c_d = dev<uint32_t>(dm.size());
                if (!w->c_lo || !w->c_sc || !w->c_d) return "raon1 gpu: out of device memory (c32; IE_RAON_C32=0 runs without)";
                alloc->h2d(w->c_lo, lo.data(), lo.size()); alloc->h2d(w->c_sc, sm.data(), sm.size() * 2); alloc->h2d(w->c_d, dm.data(), dm.size() * 4);
            }
        }
        q8buf = dev<uint8_t>(size_t(kmax / 32) * sizeof(block_q8_1x));
        q8rows = dev<uint8_t>(size_t(kMaxLaneRows) * (kmax / 32) * sizeof(block_q8_1x));
        if (kmax && !q8buf) return "raon1 gpu: out of device memory (q8 row)";
        return {};
    }
    std::string make_f16_copies() {
        std::vector<RawW*> ws;
        for (auto& y : L)
            for (RawW* w : {&y.wq, &y.wk, &y.wv, &y.wg, &y.wo, &y.q_a, &y.q_b, &y.kv_a, &y.gate, &y.gt, &y.up, &y.down, &y.gate_s, &y.up_s, &y.down_s})
                if (w->d && w->N % 16 == 0) ws.push_back(w);
        // host decode + transpose in parallel, uploads in order, 8 matrices at a time
        for (size_t b0 = 0; b0 < ws.size(); b0 += 8) {
            const size_t nb = std::min<size_t>(8, ws.size() - b0);
            std::vector<std::vector<sycl::half>> out(nb);
            std::vector<std::string> err(nb);
            std::vector<std::thread> th;
            for (size_t i = 0; i < nb; ++i)
                th.emplace_back([&, i] {
                    const RawW& w = *ws[b0 + i];
                    std::vector<float> h;
                    if (auto e = host_f32(g->find_tensor(w.name), h); !e.empty()) { err[i] = e; return; }
                    out[i].resize(size_t(w.K) * w.N);
                    for (uint32_t n = 0; n < w.N; ++n)
                        for (uint32_t k = 0; k < w.K; ++k) out[i][size_t(k) * w.N + n] = sycl::half(h[size_t(n) * w.K + k]);
                });
            for (auto& t : th) t.join();
            for (size_t i = 0; i < nb; ++i) {
                if (!err[i].empty()) return err[i];
                RawW& w = *ws[b0 + i];
                w.w16 = dev<sycl::half>(out[i].size());
                if (!w.w16) return "raon1 gpu: out of device memory (f16 copies; IE_RAON_F16_DENSE=0 runs without them)";
                alloc->h2d(w.w16, out[i].data(), out[i].size() * 2);
            }
        }
        return {};
    }

    std::string load(DeviceAllocator& a, const GgufReader& gg, const Raon1Config& cc, uint32_t ctx, uint32_t n_layers,
                     uint32_t first_layer) {
        alloc = &a; g = &gg; c = cc; max_ctx = ctx;
        if (first_layer >= c.n_layer) return "raon1 gpu: first layer past the model";
        l0 = first_layer;
        n_run = n_layers ? std::min(n_layers, c.n_layer - l0) : c.n_layer - l0;
        if (c.hc > uint32_t(kMaxHc)) return "raon1 gpu: more than 8 mHC streams";
        if (c.kda_dim != 128) return "raon1 gpu: the RDA kernels take 128-wide heads only";
        if (!c.expert_norm) return "raon1 gpu: the router kernel always normalizes the expert weights (expert_weights_norm is false)";
        const uint32_t di = c.d_inner(), K1 = c.conv_k - 1;
        L.resize(n_run);
        std::string e;
        auto F = [&](const std::string& n, float*& p) { if (e.empty()) e = up_f32(n, p); };
        auto W = [&](const std::string& n, RawW& w) { if (e.empty()) e = up_raw(n, w); };
        for (uint32_t l = 0; l < n_run && e.empty(); ++l) {
            Layer& y = L[l];
            const std::string b = "blk." + std::to_string(l0 + l) + ".";
            F(b + "attn_norm.weight", y.attn_norm); F(b + "ffn_norm.weight", y.ffn_norm);
            const char* site[2] = {"attn", "ffn"};
            for (int s = 0; s < 2; ++s) {
                F(b + "hc_" + site[s] + "_fn.weight", y.hc_fn[s]);
                F(b + "hc_" + site[s] + "_base.weight", y.hc_base[s]);
                F(b + "hc_" + site[s] + "_scale.weight", y.hc_scale[s]);
            }
            if (!c.is_mla[l0 + l]) {
                W(b + "attn_q.weight", y.wq); W(b + "attn_k.weight", y.wk); W(b + "attn_v.weight", y.wv);
                W(b + "ssm_g.weight", y.wg); W(b + "attn_output.weight", y.wo);
                F(b + "ssm_conv1d_q.weight", y.conv[0]); F(b + "ssm_conv1d_k.weight", y.conv[1]); F(b + "ssm_conv1d_v.weight", y.conv[2]);
                F(b + "ssm_f_a.weight", y.f_a); F(b + "ssm_f_b.weight", y.f_b); F(b + "ssm_beta.weight", y.beta); F(b + "ssm_rda.weight", y.rda);
                if (e.empty()) {   // beta's and the write gate's rows stacked: one 2 * n_head matvec
                    const size_t rows = size_t(c.n_head) * c.hidden;
                    y.brda = dev<float>(2 * rows);
                    if (!y.brda) e = "raon1 gpu: out of device memory (beta / rda)";
                    else { Q().memcpy(y.brda, y.beta, rows * 4); Q().memcpy(y.brda + rows, y.rda, rows * 4).wait(); }
                    auto is_bf16 = [&](const char* n2) { const GgufTensorInfo* ti2 = g->find_tensor(b + n2); return ti2 && ti2->dtype == DType::kBF16; };
                    if (e.empty() && bf16_mv && is_bf16("ssm_f_a.weight") && is_bf16("ssm_f_b.weight") && is_bf16("ssm_beta.weight") &&
                        is_bf16("ssm_rda.weight")) {   // BF16 copies (exact: the file's values are BF16), then drop the f32 ones
                        const uint64_t na = uint64_t(c.f_rank) * c.hidden, nb2 = uint64_t(c.d_inner()) * c.f_rank, nr = 2 * rows;
                        y.f_a16 = to_bf16(y.f_a, na); y.f_b16 = to_bf16(y.f_b, nb2); y.brda16 = to_bf16(y.brda, nr);
                        if (!y.f_a16 || !y.f_b16 || !y.brda16) e = "raon1 gpu: out of device memory (BF16 copies)";
                        else {
                            drop(y.f_a, na * 4); drop(y.f_b, nb2 * 4); drop(y.brda, nr * 4); drop(y.beta, rows * 4); drop(y.rda, rows * 4);
                            y.f_a = y.f_b = y.brda = y.beta = y.rda = nullptr;
                        }
                    }
                }
                F(b + "ssm_a", y.A); F(b + "ssm_dt.bias", y.dtb); F(b + "ssm_norm.weight", y.onorm);
                if (e.empty()) {
                    y.conv_state = dev<float>(size_t(3) * K1 * di);
                    y.S = dev<float>(size_t(c.n_head) * 128 * 128);
                    if (!y.conv_state || !y.S) e = "raon1 gpu: out of device memory (RDA state)";
                }
            } else {
                W(b + "attn_q_a.weight", y.q_a); W(b + "attn_q_b.weight", y.q_b); W(b + "attn_kv_a_mqa.weight", y.kv_a);
                W(b + "attn_gate.weight", y.gate); W(b + "attn_output.weight", y.wo);
                F(b + "attn_q_a_norm.weight", y.q_a_norm); F(b + "attn_kv_a_norm.weight", y.kv_a_norm);
                F(b + "attn_k_b.weight", y.k_b); F(b + "attn_v_b.weight", y.v_b);
                if (e.empty()) {   // transposed f16 copies for the per-head GEMMs of prompt pieces
                    const uint32_t nh = c.n_head, R = c.kv_rank, nn = c.key_mla - c.rope_dims, dv = c.value_mla;
                    std::vector<float> kb, vb;
                    e = host_f32(g->find_tensor(b + "attn_k_b.weight"), kb);
                    if (e.empty()) e = host_f32(g->find_tensor(b + "attn_v_b.weight"), vb);
                    if (e.empty()) {
                        std::vector<sycl::half> kt(size_t(nh) * nn * R), vt(size_t(nh) * R * dv);
                        for (uint32_t h2 = 0; h2 < nh; ++h2)
                            for (uint32_t r = 0; r < R; ++r) {
                                for (uint32_t i = 0; i < nn; ++i) kt[(size_t(h2) * nn + i) * R + r] = sycl::half(kb[(size_t(h2) * R + r) * nn + i]);
                                for (uint32_t d = 0; d < dv; ++d) vt[(size_t(h2) * R + r) * dv + d] = sycl::half(vb[(size_t(h2) * dv + d) * R + r]);
                            }
                        y.kbT = dev<sycl::half>(kt.size()); y.vbT = dev<sycl::half>(vt.size());
                        if (!y.kbT || !y.vbT) e = "raon1 gpu: out of device memory (k_b / v_b copies)";
                        else { alloc->h2d(y.kbT, kt.data(), kt.size() * 2); alloc->h2d(y.vbT, vt.data(), vt.size() * 2); }
                    }
                }
                if (e.empty()) {
                    // + 64 rows, all zero: the XMX flash decoding reads whole 64-key blocks (rows past the chunk are masked, so
                    // they only need to be finite)
                    const size_t cn = size_t(max_ctx + 64) * (c.kv_rank + c.rope_dims);
                    y.cache = dev<sycl::half>(cn);
                    if (!y.cache) e = "raon1 gpu: out of device memory (MLA cache)";
                    else Q().memset(y.cache, 0, cn * 2).wait();
                }
            }
            if (!c.is_moe(l0 + l)) {
                W(b + "ffn_gate.weight", y.gt); W(b + "ffn_up.weight", y.up); W(b + "ffn_down.weight", y.down);
            } else {
                F(b + "ffn_gate_inp.weight", y.gate_inp); F(b + "exp_probs_b.bias", y.probs_b);
                if (e.empty()) {   // gate and up in one allocation: the grouped kernel reads up at a fixed offset from gate
                    const GgufTensorInfo* tg = g->find_tensor(b + "ffn_gate_exps.weight");
                    const GgufTensorInfo* tu = g->find_tensor(b + "ffn_up_exps.weight");
                    uint8_t* gu = (tg && tu) ? dev<uint8_t>(tg->nbytes + tu->nbytes) : nullptr;
                    if (!gu) e = "raon1 gpu: out of device memory (expert gate/up banks)";
                    else if ((e = up_raw(b + "ffn_gate_exps.weight", y.gate_e, gu)).empty()) e = up_raw(b + "ffn_up_exps.weight", y.up_e, gu + tg->nbytes);
                }
                W(b + "ffn_down_exps.weight", y.down_e);
                W(b + "ffn_gate_shexp.weight", y.gate_s); W(b + "ffn_up_shexp.weight", y.up_s); W(b + "ffn_down_shexp.weight", y.down_s);
                if (c.steered(l0 + l)) F(b + "ffn_effort_steer.weight", y.steer);
            }
        }
        if (e.empty() && has_head()) { F("output_norm.weight", out_norm); W("output.weight", output); }
        if (e.empty() && dense_f16) e = make_f16_copies();
        if (e.empty() && use_c32) e = make_c32_copies();
        if (e.empty() && expert_gemv) {
            eq8 = dev<uint8_t>(size_t(kMaxLaneRows) * (c.hidden / 32) * sizeof(block_q8_1x));                   // (lanes: up to 16 rows)
            dq8 = dev<uint8_t>(size_t(kMaxLaneRows) * c.top_k * (c.expert_ffn / 32) * sizeof(block_q8_1x));
            if (!eq8 || !dq8) e = "raon1 gpu: out of device memory (expert q8 rows)";
        }
        if (e.empty() && down_soa_on && expert_gemv && down_q8 && eq8) {
            for (uint32_t l = 0; l < n_run && e.empty(); ++l) {
                Layer& y = L[l];
                BankQ dk;
                if (!c.is_moe(l0 + l) || !(y.gate_e.dt == DType::kQ4_K && y.up_e.dt == DType::kQ4_K && y.gate_e.N % 64 == 0 &&
                                      c.hidden % 256 == 0 && qwen4_bank_kind(y.down_e.dt, y.down_e.K, dk))) continue;
                const uint64_t dslot = uint64_t(y.down_e.N) * y.down_e.col_bytes;
                if (raon1_down_soa_reorder(Q(), y.down_e.dt, const_cast<uint8_t*>(y.down_e.d), dslot, y.down_e.K, y.down_e.N, c.n_expert))
                    y.down_soa = true;
            }
            static bool said = false;
            if (!said) { said = true; std::fprintf(stderr, "[raon1] expert down: separate quants / scales (IE_RAON_DOWN_SOA)\n"); }
        }
        if (!e.empty()) { free_all(); return e; }
        reset();
        lanes_init();
        return {};
    }

    // ---- request lanes (phase 1): each conversation's state in its own buffers, one lane at a time ----------------------
    // A lane = the RDA layers' conv tails and S, the MLA layers' latent caches, and its position. select_lane points the layers
    // at a lane's buffers (the kernels are unchanged); lane 0 is the state allocated at load.
    struct LaneState {
        std::vector<float*> conv, S;           // per layer (null outside the RDA layers)
        std::vector<sycl::half*> cache;        // per layer (null outside the MLA layers)
        uint32_t pos = 0;
    };
    std::vector<LaneState> lanes;
    uint32_t cur_lane = 0;
    // Lanes mode (forward_lanes): row r of the call is one token of lane row_lane[r] at position row_pos[r]; the layers' state
    // parts (conv tails, recurrence, MLA cache store and attention) run per row on that lane's buffers, the rest on all rows.
    static constexpr uint32_t kMaxLaneRows = 16;
    std::vector<uint32_t> row_lane, row_pos;
    int32_t* d_posv = nullptr;          // [kMaxLaneRows] the rows' positions on the card
    void* q8rows = nullptr;             // [kMaxLaneRows] rows of quantize_q8_1 output (the batched GEMVs)
    sycl::half* ylog16 = nullptr;       // [kMaxLaneRows][vocab] the rows' head outputs
    float* lg_rows = nullptr;           // [kMaxLaneRows][vocab] as f32
    // RDA over all rows at once: [layer][0 = S, 1 = conv tails][kMaxLaneRows] the rows' lane state pointers, uploaded each
    // batched step (IE_RAON_RDA_LANES=0: one conv / recurrence launch per row, as before)
    float** rda_tab = nullptr;
    bool rda_rows_on = [] { const char* v = std::getenv("IE_RAON_RDA_LANES"); return !(v && *v == '0'); }();
    bool lanes_on() const { return !row_lane.empty(); }
    void lanes_init() {   // lane 0 = the buffers the load allocated
        LaneState z;
        for (auto& y : L) { z.conv.push_back(y.conv_state); z.S.push_back(y.S); z.cache.push_back(y.cache); }
        lanes.assign(1, z);
        cur_lane = 0;
    }
    // Grow to n lanes (each new lane zero, position 0); stops early when the card is out of memory. Returns the lane count.
    uint32_t add_lanes(uint32_t n) {
        const uint32_t di = c.d_inner(), K1 = c.conv_k - 1;
        const size_t cn = size_t(max_ctx + 64) * (c.kv_rank + c.rope_dims);
        while (lanes.size() < n) {
            LaneState z;
            bool ok = true;
            for (const auto& y : L) {
                float* cv = nullptr; float* sv = nullptr; sycl::half* ca = nullptr;
                if (y.conv_state) { cv = dev<float>(size_t(3) * K1 * di); ok = ok && cv; if (cv) Q().memset(cv, 0, size_t(3) * K1 * di * 4); }
                if (y.S) { sv = dev<float>(size_t(c.n_head) * 128 * 128); ok = ok && sv; if (sv) Q().memset(sv, 0, size_t(c.n_head) * 128 * 128 * 4); }
                if (y.cache) { ca = dev<sycl::half>(cn); ok = ok && ca; if (ca) Q().memset(ca, 0, cn * 2); }
                z.conv.push_back(cv); z.S.push_back(sv); z.cache.push_back(ca);
                if (!ok) break;
            }
            Q().wait();
            if (!ok) {   // give this partial lane's buffers back
                for (float* p : z.conv) drop(p, size_t(3) * K1 * di * 4);
                for (float* p : z.S) drop(p, size_t(c.n_head) * 128 * 128 * 4);
                for (sycl::half* p : z.cache) drop(p, cn * 2);
                break;
            }
            lanes.push_back(z);
        }
        return uint32_t(lanes.size());
    }
    void select_lane(uint32_t i) {
        if (i >= lanes.size() || i == cur_lane) return;
        Q().wait();
        lanes[cur_lane].pos = pos;
        for (size_t l = 0; l < L.size(); ++l) { L[l].conv_state = lanes[i].conv[l]; L[l].S = lanes[i].S[l]; L[l].cache = lanes[i].cache[l]; }
        pos = lanes[i].pos;
        cur_lane = i;
    }
    void reset() {   // the current lane
        pos = 0;
        auto& q = Q();
        const uint32_t di = c.d_inner(), K1 = c.conv_k - 1;
        for (auto& y : L) {
            if (y.conv_state) q.memset(y.conv_state, 0, size_t(3) * K1 * di * 4);
            if (y.S) q.memset(y.S, 0, size_t(c.n_head) * 128 * 128 * 4);
        }
        q.wait();
    }

    std::string ensure_scratch(uint32_t T) {
        if (T <= maxT) return {};
        T = (T + 15) / 16 * 16;   // gemm_fp16 may write whole 8-row tiles past the last row
        const uint32_t H = c.hidden, hc = c.hc, di = c.d_inner(), nh = c.n_head, R = c.kv_rank, nk = c.key_mla, dv = c.value_mla;
        const size_t wide = std::max<size_t>({size_t(di), size_t(nh) * nk, size_t(nh) * dv, size_t(c.ffn), size_t(c.kv_rank) + c.rope_dims, size_t(H)});
        maxT = T;
        ++scratch_gen;   // new buffers: recorded graphs point at the old ones
        if (!d_pos) { d_pos = dev<int32_t>(1); lg_all = dev<float>(c.vocab); }
        inp = dev<float>(size_t(T) * hc * H); x = dev<float>(size_t(T) * H); branch = dev<float>(size_t(T) * H);
        post = dev<float>(size_t(T) * hc); comb = dev<float>(size_t(T) * hc * hc);
        x16 = dev<sycl::half>(size_t(T) * wide); h16 = dev<sycl::half>(size_t(T) * wide);
        y16 = dev<sycl::half>(std::max<size_t>(size_t(T) * wide, c.vocab));
        q = dev<float>(size_t(T) * wide); k = dev<float>(size_t(T) * wide); v = dev<float>(size_t(T) * wide);
        g1 = dev<float>(size_t(T) * di); g2 = dev<float>(size_t(T) * di); o = dev<float>(size_t(T) * wide);
        tmp = dev<float>(size_t(T) * wide); tmp2 = dev<float>(size_t(T) * std::max<uint32_t>(c.f_rank, c.hc_mix()));
        bt = dev<float>(size_t(T) * nh); dl = dev<float>(size_t(T) * 2 * nh);
        ql = dev<float>(size_t(T) * nh * R); ol = dev<float>(size_t(T) * nh * R);
        if (!sc) sc = dev<float>(size_t(nh) * max_ctx);   // one-token attention only (prompt pieces use the GEMM path)
        if (!fd_o) {
            fd_m = dev<float>(size_t(kFdChunks) * 64); fd_l = dev<float>(size_t(kFdChunks) * 64);
            fd_o = dev<float>(size_t(kFdChunks) * 64 * 512);
        }
        rl = dev<float>(size_t(T) * c.n_expert); tw = dev<float>(size_t(T) * c.top_k); ti = dev<int32_t>(size_t(T) * c.top_k);
        ye = dev<float>(size_t(H));
        hc_part = dev<float>(size_t(T) * (H / kHcChunk2) * kHcVals);   // sized for one-token steps' narrower chunks and more values
        const size_t P = size_t(T) * c.top_k, F = c.expert_ffn;
        aq8s = dev<uint8_t>(P * (H / 32) * sizeof(block_q8_1s));
        amega = dev<sycl::half>(P * H); gg16 = dev<sycl::half>(P * F); uu16 = dev<sycl::half>(P * F); hh16 = dev<sycl::half>((P + 16) * F);   // + 16 rows: the DPAS down's 8-row A tiles
        ed32 = dev<float>((P + 16) * H);   // the f16-down path's output (16 spare rows: gemm_fp16's tile overrun)
        dq8T = dev<uint8_t>(P * (F / 32) * sizeof(block_q8_1x)); jobs3 = dev<int32_t>(P * 3);
        dd16 = dev<sycl::half>(P * H); jobs = dev<int32_t>((P + c.n_expert) * 4); prow = dev<int32_t>(P); ptok = dev<int32_t>(P); pw = dev<float>(P);
        ctx_pad = (max_ctx + 15) / 16 * 16;
        const uint32_t KV = c.kv_rank + c.rope_dims;
        if (!att_kt) {
            att_kt = dev<sycl::half>(size_t(KV) * ctx_pad); att_v = dev<sycl::half>(size_t(ctx_pad) * c.kv_rank);
            att_rows = uint32_t(std::clamp<uint64_t>((uint64_t(64) << 20) / ctx_pad / 16 * 16, 16, 4096));
            att_s = dev<float>(size_t(att_rows + 16) * ctx_pad); att_p = dev<sycl::half>(size_t(att_rows + 16) * ctx_pad);
        }
        att_q = dev<sycl::half>(size_t(T) * c.n_head * KV);
        abs_a = dev<sycl::half>(size_t(c.n_head) * T * c.kv_rank); abs_c = dev<float>(size_t(c.n_head) * T * c.kv_rank);
        if (!ye || !pw || !att_q || !att_p) return "raon1 gpu: out of device memory (scratch)";
        return {};
    }

    // ---- small kernels ----------------------------------------------------------------------------------------------
    void to16(const float* a, sycl::half* b, size_t n) { pf("raon L404", sycl::range<1>(n), [=](sycl::id<1> i) { b[i] = sycl::half(a[i]); }); }
    void to32(const sycl::half* a, float* b, size_t n) { pf("raon L405", sycl::range<1>(n), [=](sycl::id<1> i) { b[i] = float(a[i]); }); }
    // Y[t][n] = sum_k W[n][k] X[t][k] (W f32 [N][K]); one sub-group per output.
    void matvec(const float* W, const float* X, uint32_t ldx, float* Y, uint32_t ldy, uint32_t N, uint32_t K, uint32_t T) {
        constexpr int SG = 32;
        pf("raon L409", sycl::nd_range<1>(size_t(T) * N * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const size_t gi = it.get_group(0);
            const uint32_t t = uint32_t(gi / N), n = uint32_t(gi % N), l = uint32_t(it.get_local_id(0));
            const float* w = W + size_t(n) * K;
            const float* xx = X + size_t(t) * ldx;
            float s = 0;
            for (uint32_t i = l; i < K; i += SG) s += w[i] * xx[i];
            s = sycl::reduce_over_group(it.get_sub_group(), s, sycl::plus<float>());
            if (l == 0) Y[size_t(t) * ldy + n] = s;
        });
    }
    // Y[t][n] = sum_k W[n][k] X[t][k], W BF16 bits [N][K] (K % 8 == 0, ldx % 4 == 0): a work-group per output, NSG = K / 512
    // sub-groups (1 .. 8) along the row, 16-byte loads (8 weights, two float4 of X), one work-group sum.
    void matvec_bf16(const uint16_t* W, const float* X, uint32_t ldx, float* Y, uint32_t ldy, uint32_t N, uint32_t K, uint32_t T) {
        constexpr int SG = 16;
        const uint32_t NSG = std::clamp<uint32_t>(K / 512, 1u, 8u), WGS = NSG * SG, KV = K / 8;
        pf("raon matvec bf16", sycl::nd_range<1>(size_t(T) * N * WGS, WGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const size_t gi = it.get_group(0);
            const uint32_t t = uint32_t(gi / N), n = uint32_t(gi % N), l = uint32_t(it.get_local_id(0));
            const auto* w = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(W + size_t(n) * K);
            const auto* xx = reinterpret_cast<const sycl::vec<float, 4>*>(X + size_t(t) * ldx);
            float s = 0;
            for (uint32_t v = l; v < KV; v += WGS) {
                const sycl::vec<uint32_t, 4> q = w[v];
                const sycl::vec<float, 4> x0 = xx[2 * v], x1 = xx[2 * v + 1];
                s += sycl::bit_cast<float>(uint32_t(q[0] << 16)) * x0[0] + sycl::bit_cast<float>(uint32_t(q[0] & 0xFFFF0000u)) * x0[1];
                s += sycl::bit_cast<float>(uint32_t(q[1] << 16)) * x0[2] + sycl::bit_cast<float>(uint32_t(q[1] & 0xFFFF0000u)) * x0[3];
                s += sycl::bit_cast<float>(uint32_t(q[2] << 16)) * x1[0] + sycl::bit_cast<float>(uint32_t(q[2] & 0xFFFF0000u)) * x1[1];
                s += sycl::bit_cast<float>(uint32_t(q[3] << 16)) * x1[2] + sycl::bit_cast<float>(uint32_t(q[3] & 0xFFFF0000u)) * x1[3];
            }
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            if (l == 0) Y[size_t(t) * ldy + n] = s;
        });
    }
    // BF16 when the layer has the copy and the shapes allow the vector loads, else the f32 kernel
    void mv(const uint16_t* W16, const float* W, const float* X, uint32_t ldx, float* Y, uint32_t ldy, uint32_t N, uint32_t K, uint32_t T) {
        if (W16 && K % 8 == 0 && ldx % 4 == 0) matvec_bf16(W16, X, ldx, Y, ldy, N, K, T);
        else matvec(W, X, ldx, Y, ldy, N, K, T);
    }
    // X16 rows -> raw GEMV per row -> f32 Y [T][N] (ldy). The slice at byte off (an expert).
    // q8_reuse (one row): the caller's previous mm read the same X16, so its int8 copy in q8buf is still valid -- used only if
    // that call really quantized this X16 with this K (q8_from / q8_k); any call without q8_reuse forgets it.
    const sycl::half* q8_from = nullptr;
    uint32_t q8_k = 0;
    std::string mm(const RawW& w, const sycl::half* X16, uint32_t ldx, float* Y, uint32_t ldy, uint32_t T, uint64_t off = 0,
                   bool q8_reuse = false) {
        if (!q8_reuse) q8_from = nullptr;
        // several rows: the XMX GEMMs (16 rows a call; they do nothing on a shape they do not take, so it is checked here)
        // or the bank's batched rows; else one GEMV a row
        if (T > 1 && !lanes_on() && w.w16 && off == 0 && ldx == w.K && ldy == w.N) {   // (lanes: one-row GEMVs per row below)
            // gemm_fp16 stores whole 8x16 tiles: N is a multiple of 16 (checked at load) and the scratch rows are padded to 16
            gemm_fp16(Q(), X16, w.w16, Y, T, w.N, w.K);
            return {};
        }
        if (T > 1 && lanes_on() && w.c_lo && off == 0 && ldx == w.K && T <= kMaxLaneRows && q8rows) {
            // lanes: the rows' int8 GEMV, each weight read once for all rows (Q6_K / Q4_K: a row equals its one-row call bit for bit)
            quantize_q8_1(Q(), X16, q8rows, uint64_t(T) * w.K);
            if (w.dt == DType::kQ8_0)
                gemv_q8_0_soa_q8_batched_sel(Q(), q8rows, reinterpret_cast<const int8_t*>(w.c_lo), static_cast<const uint16_t*>(w.c_d), y16, w.K, w.N, T);
            else if (w.dt == DType::kQ6_K)
                gemv_q6k_c32_q8(Q(), q8rows, w.c_lo, static_cast<const uint8_t*>(w.c_hi), static_cast<const int8_t*>(w.c_sc),
                                static_cast<const uint16_t*>(w.c_d), y16, w.K, w.N, T);
            else
                gemv_q4k_c32_q8(Q(), q8rows, w.c_lo, static_cast<const uint16_t*>(w.c_sc), static_cast<const uint32_t*>(w.c_d), y16, w.K, w.N, T);
            const uint32_t N = w.N; sycl::half* ys = y16;
            pf("raon c32 rows to f32", sycl::range<2>(T, N), [=](sycl::id<2> i) { Y[i[0] * ldy + i[1]] = float(ys[i[0] * N + i[1]]); });
            return {};
        }
        if (T == 1 && w.c_lo && off == 0) {   // one row: int8 activations + the c32 int-dot GEMV
            if (!(q8_reuse && q8_from == X16 && q8_k == w.K)) { quantize_q8_1(Q(), X16, q8buf, w.K); q8_from = X16; q8_k = w.K; }
            if (w.dt == DType::kQ8_0)
                gemv_q8_0_soa_q8_v2(Q(), q8buf, reinterpret_cast<const int8_t*>(w.c_lo), static_cast<const uint16_t*>(w.c_d), y16, w.K, w.N);
            else if (w.dt == DType::kQ6_K)
                gemv_q6k_c32_q8(Q(), q8buf, w.c_lo, static_cast<const uint8_t*>(w.c_hi), static_cast<const int8_t*>(w.c_sc),
                                static_cast<const uint16_t*>(w.c_d), y16, w.K, w.N, 1);
            else
                gemv_q4k_c32_q8(Q(), q8buf, w.c_lo, static_cast<const uint16_t*>(w.c_sc), static_cast<const uint32_t*>(w.c_d), y16, w.K, w.N, 1);
            const uint32_t N = w.N; sycl::half* ys = y16;
            pf("raon c32 to f32", sycl::range<1>(N), [=](sycl::id<1> i) { Y[i] = float(ys[i]); });
            return {};
        }
        const bool xmx_shape = w.N % 64 == 0 && w.K % 256 == 0;
        BankQ kind;
        if (T > 1 && !lanes_on() && ldx == w.K && xmx_shape && (w.dt == DType::kQ4_K || (w.dt == DType::kQ6_K && w.K <= 4096))) {
            for (uint32_t m0 = 0; m0 < T; m0 += 16) {
                const uint32_t m = std::min<uint32_t>(16, T - m0);
                if (w.dt == DType::kQ4_K) gemm_q4_K_xmx(Q(), X16 + size_t(m0) * ldx, w.d + off, y16 + size_t(m0) * w.N, m, w.K, w.N);
                else gemm_q6_K_xmx(Q(), X16 + size_t(m0) * ldx, w.d + off, y16 + size_t(m0) * w.N, m, w.K, w.N);
            }
        } else if (T > 1 && !lanes_on() && ldx == w.K && qwen4_bank_kind(w.dt, w.K, kind)) {
            qwen4_bank_gemm(Q(), kind, X16, w.d + off, y16, T, w.K, w.N);
        } else for (uint32_t t = 0; t < T; ++t)
            if (auto e = gemv_raw(Q(), X16 + size_t(t) * ldx, w, off, y16 + size_t(t) * w.N); !e.empty()) return e;
        const uint32_t N = w.N;
        sycl::half* ys = y16;
        pf("raon L443", sycl::range<2>(T, N), [=](sycl::id<2> i) { Y[i[0] * ldy + i[1]] = float(ys[i[0] * N + i[1]]); });
        return {};
    }
    // Y = rmsnorm(X) * w row by row (n wide, eps), optionally also as f16.
    void rmsnorm(const float* X, uint32_t ldx, const float* w, float* Y, uint32_t ldy, sycl::half* Y16, uint32_t ld16, uint32_t n, uint32_t T, float eps) {
        constexpr int WG = 256;
        pf("raon L449", sycl::nd_range<1>(size_t(T) * WG, WG), [=](sycl::nd_item<1> it) {
            const uint32_t t = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
            const float* xx = X + size_t(t) * ldx;
            float s = 0;
            for (uint32_t i = l; i < n; i += WG) s += xx[i] * xx[i];
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(s / float(n) + eps);
            for (uint32_t i = l; i < n; i += WG) {
                const float yv = xx[i] * r * (w ? w[i] : 1.0f);
                if (Y) Y[size_t(t) * ldy + i] = yv;
                if (Y16) Y16[size_t(t) * ld16 + i] = sycl::half(yv);
            }
        });
    }
    // build_hc_pre: the selectors from fn . streams / rms, the Helmert-chart combination, x = sum_i pre[i] * stream_i.
    // Three kernels: the mixes and the sum of squares (one work-group per token), the small hc x hc math (one work-item
    // per token: its private arrays would not fit 256 work-items), the mix of the streams.
    void hc_pre(const float* fn, const float* scale, const float* base, uint32_t T) {
        const uint32_t H = c.hidden, hc = c.hc, nm = hc - 1, hm = c.hc_mix();
        const float eps = c.hc_eps, mag = c.hc_magnitude;
        float *I = inp, *X = x, *P = post, *CB = comb, *M = tmp2, *PRE = bt, *SS = dl;   // bt / dl: free outside the RDA step
        matvec(fn, I, hc * H, M, hm, hm, hc * H, T);   // mixes before the 1/rms
        constexpr int WG = 256;
        pf("raon L472", sycl::nd_range<1>(size_t(T) * WG, WG), [=](sycl::nd_item<1> it) {
            const uint32_t t = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
            const float* f = I + size_t(t) * hc * H;
            float s = 0;
            for (uint32_t i = l; i < hc * H; i += WG) s += f[i] * f[i];
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            if (l == 0) SS[t] = s;
        });
        pf("raon L480", sycl::range<1>(T), [=](sycl::id<1> id) {
            const uint32_t t = uint32_t(id[0]);
            const float r = 1.0f / sycl::sqrt(SS[t] / float(hc * H) + eps);
            const float* m = M + size_t(t) * hm;
            for (uint32_t i = 0; i < hc; ++i) PRE[size_t(t) * hc + i] = sigm(m[i] * r * scale[0] + base[i]);
            for (uint32_t i = 0; i < hc; ++i) P[size_t(t) * hc + i] = mag * sigm(m[hc + i] * r * scale[1] + base[hc + i]);
            auto hel = [=](uint32_t i, uint32_t j) { return (i <= j ? 1.0f : i == j + 1 ? -float(j + 1) : 0.0f) / sycl::sqrt(float((j + 1) * (j + 2))); };
            auto zz = [=](uint32_t j, uint32_t bb) { const uint32_t kk = j + nm * bb; return m[2 * hc + kk] * r * scale[2] + base[2 * hc + kk]; };
            // E[i2 + hc * i] = sum_bb Hm(i2, bb) * sum_j Hm(i, j) Z(j, bb); first pass: the max of -E / chart
            float mx = -INFINITY;
            for (int pass = 0; pass < 2; ++pass) {
                const float rho = sycl::fmax(mx, 0.0f) + 1.0f, gam = sigm(scale[3]);
                for (uint32_t i = 0; i < hc; ++i)
                    for (uint32_t i2 = 0; i2 < hc; ++i2) {
                        float a = 0;
                        for (uint32_t bb = 0; bb < nm; ++bb) {
                            float e1 = 0;
                            for (uint32_t j = 0; j < nm; ++j) e1 += hel(i, j) * zz(j, bb);
                            a += hel(i2, bb) * e1;
                        }
                        const float id2 = (i == i2) ? 1.0f : 0.0f;
                        const float chart = id2 * 0.5f + 0.5f / float(hc);
                        if (pass == 0) mx = sycl::fmax(mx, -a / chart);
                        else CB[size_t(t) * hc * hc + i2 + hc * i] = (a / rho + chart - id2) * gam + id2;
                    }
            }
        });
        pf("raon L507", sycl::range<2>(T, H), [=](sycl::id<2> id) {
            const size_t t = id[0], hh = id[1];
            float a = 0;
            for (uint32_t i = 0; i < hc; ++i) a += I[(t * hc + i) * H + hh] * PRE[t * hc + i];
            X[t * H + hh] = a;
        });
    }
    // hc_post, then hc_pre and the RMSNorm, in ONE kernel (a work-group per token): do_post = the previous branch's post-mix
    // (with the post / comb the last hc_pre wrote); fn null = the post-mix only. Each thread owns columns h: it writes and
    // re-reads only its own columns, and the sums meet in group reductions. Same maths and order as hc_post + hc_pre + rmsnorm.
    static constexpr uint32_t kFusedHm = 17;   // 4 streams (2 * 4 + 3 * 3): the selector sums live in registers
    bool hc_fusable() const { return c.hc_mix() == kFusedHm && c.hidden % kHcChunk == 0 && hc_part; }
    // Two kernels (the one-work-group version ran 100 us a call at one token, reading the 17 selector rows on one core):
    //  A: a work-group per (token, 64-column chunk): the post-mix of its columns (optional), then its partial sum of squares
    //     and the HM partial selector dots -> hc_part[t][chunk][HM + 1];
    //  B: a work-group per token: the chunks' sums, the hc x hc maths (one thread), the stream mix and the RMSNorm.
    static constexpr uint32_t kHcChunk = 64;
    // One-token steps (IE_RAON_HCA2=0 turns it off): A with 32 columns and 4 row slices a work-group (128 threads; twice the
    // groups, a quarter of the selector rows a thread), B adds the chunk partials with all its threads. Slice 0 writes the
    // post-mixed streams; every slice recomputes them for its rows. Decode 68.0 -> 73.3 tok/s; prompt pieces keep A
    // (A2 read prompts 3.8 % slower: T x 40 groups are already enough). Index arithmetic: proof/HcA2.lean in the run notes.
    static constexpr uint32_t kHcChunk2 = 32, kHcSlices = 4;
    // ... and A2 also sums the streams' 10 pairwise dot products (their Gram matrix, 4 streams), so B2 gets the mixed row's norm
    // as sum_s,s' pre_s pre_s' G[s][s'] and runs as H / 256 work-groups (B was one work-group: one core, 14 us a call).
    static constexpr uint32_t kHcGram = 10, kHcVals = kFusedHm + 1 + kHcGram;   // 17 selector dots, the squares, the Gram pairs
    const bool hca2_on = [] { const char* v = std::getenv("IE_RAON_HCA2"); return !(v && *v == '0'); }();
    float* hc_part = nullptr;   // [maxT][H / kHcChunk2][kFusedHm + 1] (prompt pieces use H / kHcChunk chunks)
    // B2 (one token, after A2): H / 256 work-groups. Each adds the NC chunk partials of the kHcVals values (9 threads per
    // value, then one), does B's hc x hc maths (group 0 alone writes post and comb for the next post-mix), takes the mixed row's
    // squared norm from the Gram pairs, and mixes and normalizes its own 256 columns.
    void hc_b2(const float* fn, const float* scale, const float* base, const float* norm_w, uint32_t NC) {
        (void)fn;
        const uint32_t H = c.hidden, hc = c.hc, nm = hc - 1;
        const float eps = c.hc_eps, mag = c.hc_magnitude, neps = c.eps;
        float *I = inp, *P = post, *CB = comb, *X = x, *PT = hc_part; sycl::half* X16 = x16;
        constexpr uint32_t HM = kFusedHm, NV = kHcVals;
        constexpr int WG = 256;
        sb("raon hc B2", [&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sp(sycl::range<1>(kMaxHc + NV + kMaxHc * kMaxHc + 1), h);   // pre, sums, E, rho
            sycl::local_accessor<float, 1> part(sycl::range<1>(WG), h);
            h.parallel_for(sycl::nd_range<1>(size_t(H / WG) * WG, WG), [=](sycl::nd_item<1> it) {
                const uint32_t wg = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
                constexpr uint32_t NP = WG / NV;   // 9
                if (l < NP * NV) {
                    const uint32_t vv = l % NV, pp = l / NV;
                    float a = 0;
                    for (uint32_t ck = pp; ck < NC; ck += NP) a += PT[size_t(ck) * NV + vv];
                    part[pp * NV + vv] = a;
                }
                sycl::group_barrier(it.get_group());
                if (l < NV) {
                    float a = 0;
                    for (uint32_t pp = 0; pp < NP; ++pp) a += part[pp * NV + l];
                    sp[kMaxHc + l] = a;
                }
                sycl::group_barrier(it.get_group());
                const float* acc = &sp[kMaxHc];
                float* Eb = &sp[kMaxHc + NV];
                float* rhob = &sp[kMaxHc + NV + kMaxHc * kMaxHc];
                const float rr = 1.0f / sycl::sqrt(acc[HM] / float(hc * H) + eps);
                auto hel = [=](uint32_t i, uint32_t j) { return (i <= j ? 1.0f : i == j + 1 ? -float(j + 1) : 0.0f) / sycl::sqrt(float((j + 1) * (j + 2))); };
                if (l < hc * hc) {
                    const uint32_t i = l / hc, i2 = l % hc;
                    float a = 0;
                    for (uint32_t bb = 0; bb < nm; ++bb) {
                        float e1 = 0;
                        for (uint32_t j = 0; j < nm; ++j) e1 += hel(i, j) * (acc[2 * hc + j + nm * bb] * rr * scale[2] + base[2 * hc + j + nm * bb]);
                        a += hel(i2, bb) * e1;
                    }
                    Eb[i2 + hc * i] = a;
                } else if (l < hc * hc + hc) {
                    const uint32_t i = l - hc * hc;
                    sp[i] = sigm(acc[i] * rr * scale[0] + base[i]);
                } else if (l < hc * hc + 2 * hc) {
                    const uint32_t i = l - hc * hc - hc;
                    if (wg == 0) P[i] = mag * sigm(acc[hc + i] * rr * scale[1] + base[hc + i]);
                }
                sycl::group_barrier(it.get_group());
                if (l == 0) {
                    float mx = -INFINITY;
                    for (uint32_t k = 0; k < hc * hc; ++k) {
                        const float id2 = (k % (hc + 1) == 0) ? 1.0f : 0.0f;
                        mx = sycl::fmax(mx, -Eb[k] / (id2 * 0.5f + 0.5f / float(hc)));
                    }
                    rhob[0] = sycl::fmax(mx, 0.0f) + 1.0f;
                }
                sycl::group_barrier(it.get_group());
                if (wg == 0 && l < hc * hc) {
                    const float id2 = (l % (hc + 1) == 0) ? 1.0f : 0.0f, chart = id2 * 0.5f + 0.5f / float(hc);
                    CB[l] = (Eb[l] / rhob[0] + chart - id2) * sigm(scale[3]) + id2;
                }
                // |x|^2 = sum_s,s' pre_s pre_s' G[s][s'] (pairs (s, s' >= s) after the squares' slot)
                float xs = 0;
                {
                    uint32_t k = HM + 1;
                    for (uint32_t s0 = 0; s0 < 4; ++s0)
                        for (uint32_t s1 = s0; s1 < 4; ++s1, ++k) xs += (s0 == s1 ? 1.0f : 2.0f) * sp[s0] * sp[s1] * acc[k];
                }
                const float rn = 1.0f / sycl::sqrt(xs / float(H) + neps);
                const uint32_t hh = wg * WG + l;
                float a = 0;
                for (uint32_t s2 = 0; s2 < hc; ++s2) a += I[size_t(s2) * H + hh] * sp[s2];
                const float v2 = a * rn * norm_w[hh];
                X[hh] = v2;
                X16[hh] = sycl::half(v2);
            });
        });
    }
    void hc_fused(bool do_post, const float* fn, const float* scale, const float* base, const float* norm_w, uint32_t T) {
        const bool hca2 = hca2_on && T == 1 && c.hc == 4 && c.hidden % 256 == 0;
        const uint32_t H = c.hidden, hc = c.hc, nm = hc - 1, NC = H / (hca2 ? kHcChunk2 : kHcChunk);
        const float eps = c.hc_eps, mag = c.hc_magnitude, neps = c.eps;
        float *I = inp, *B = branch, *P = post, *CB = comb, *X = x, *PT = hc_part; sycl::half* X16 = x16;
        constexpr uint32_t HM = kFusedHm, CH = kHcChunk;
        const bool pre = fn != nullptr;
        if (hca2) sb("raon hc A2", [&](sycl::handler& h) {
            constexpr uint32_t C2 = kHcChunk2, NS = kHcSlices, WG2 = C2 * NS, NSG = WG2 / 16;
            sycl::local_accessor<float, 1> sp(sycl::range<1>(kMaxHc + kMaxHc * kMaxHc), h);
            constexpr uint32_t NV = kHcVals;
            sycl::local_accessor<float, 1> red(sycl::range<1>(NSG * NV), h);   // per column half: the NV values
            h.parallel_for(sycl::nd_range<1>(size_t(T) * NC * WG2, WG2), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const uint32_t gidx = uint32_t(it.get_group(0)), t = gidx / NC, ck = gidx % NC, l = uint32_t(it.get_local_id(0));
                const uint32_t col = l % C2, slice = l / C2, hh = ck * C2 + col;
                float* f = I + size_t(t) * hc * H;
                float v[kMaxHc];
                for (uint32_t s2 = 0; s2 < hc; ++s2) v[s2] = f[size_t(s2) * H + hh];
                if (do_post) {
                    if (l < hc) sp[l] = P[size_t(t) * hc + l];
                    if (l < hc * hc) sp[kMaxHc + l] = CB[size_t(t) * hc * hc + l];
                    sycl::group_barrier(it.get_group());
                    float nv[kMaxHc];
                    for (uint32_t d = 0; d < hc; ++d) {
                        float a = 0;
                        for (uint32_t s2 = 0; s2 < hc; ++s2) a += v[s2] * sp[kMaxHc + d + hc * s2];
                        nv[d] = a + B[size_t(t) * H + hh] * sp[d];
                    }
                    for (uint32_t d = 0; d < hc; ++d) v[d] = nv[d];
                    sycl::group_barrier(it.get_group());   // every slice has read the old streams before slice 0 writes
                    if (slice == 0) for (uint32_t d = 0; d < hc; ++d) f[size_t(d) * H + hh] = nv[d];
                }
                if (!pre) return;
                auto sg = it.get_sub_group();
                const uint32_t sgi = uint32_t(sg.get_group_linear_id()), sl = uint32_t(sg.get_local_linear_id());
                const uint32_t half = sgi % (C2 / 16);   // which 16 columns of the chunk this sub-group holds
                for (uint32_t j = slice; j < NV; j += NS) {   // value j: a selector dot (< HM), the squares (HM), a Gram pair
                    float a = 0;
                    if (j < HM) { for (uint32_t s2 = 0; s2 < hc; ++s2) a += fn[size_t(j) * hc * H + size_t(s2) * H + hh] * v[s2]; }
                    else if (j == HM) { for (uint32_t s2 = 0; s2 < hc; ++s2) a += v[s2] * v[s2]; }
                    else {   // pair p = j - HM - 1 in the order (0,0) (0,1) (0,2) (0,3) (1,1) (1,2) (1,3) (2,2) (2,3) (3,3)
                        uint32_t pp = j - HM - 1, s0 = 0;
                        while (pp >= 4 - s0) { pp -= 4 - s0; ++s0; }
                        a = v[s0] * v[s0 + pp];
                    }
                    a = sycl::reduce_over_group(sg, a, sycl::plus<float>());
                    if (sl == 0) red[half * NV + j] = a;
                }
                sycl::group_barrier(it.get_group());
                if (l < NV) {   // the chunk's sums: one thread per value over the column halves
                    float a = 0;
                    for (uint32_t g2 = 0; g2 < C2 / 16; ++g2) a += red[g2 * NV + l];
                    PT[(size_t(t) * NC + ck) * NV + l] = a;
                }
            });
        });
        else sb("raon hc A", [&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sp(sycl::range<1>(kMaxHc + kMaxHc * kMaxHc), h);
            sycl::local_accessor<float, 1> red(sycl::range<1>((CH / 16) * (HM + 1)), h);   // per sub-group: HM dots + the sum of squares
            h.parallel_for(sycl::nd_range<1>(size_t(T) * NC * CH, CH), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const uint32_t gidx = uint32_t(it.get_group(0)), t = gidx / NC, ck = gidx % NC, l = uint32_t(it.get_local_id(0));
                const uint32_t hh = ck * CH + l;
                float* f = I + size_t(t) * hc * H;
                float v[kMaxHc];
                for (uint32_t s2 = 0; s2 < hc; ++s2) v[s2] = f[size_t(s2) * H + hh];
                if (do_post) {
                    if (l < hc) sp[l] = P[size_t(t) * hc + l];
                    if (l < hc * hc) sp[kMaxHc + l] = CB[size_t(t) * hc * hc + l];
                    sycl::group_barrier(it.get_group());
                    float nv[kMaxHc];
                    for (uint32_t d = 0; d < hc; ++d) {
                        float a = 0;
                        for (uint32_t s2 = 0; s2 < hc; ++s2) a += v[s2] * sp[kMaxHc + d + hc * s2];
                        nv[d] = a + B[size_t(t) * H + hh] * sp[d];
                    }
                    for (uint32_t d = 0; d < hc; ++d) { v[d] = nv[d]; f[size_t(d) * H + hh] = nv[d]; }
                }
                if (!pre) return;
                auto sg = it.get_sub_group();
                const uint32_t sgi = uint32_t(sg.get_group_linear_id()), sl = uint32_t(sg.get_local_linear_id());
                float ss = 0;
                for (uint32_t s2 = 0; s2 < hc; ++s2) ss += v[s2] * v[s2];
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                if (sl == 0) red[sgi * (HM + 1) + HM] = ss;
                for (uint32_t r = 0; r < HM; ++r) {
                    float a = 0;
                    for (uint32_t s2 = 0; s2 < hc; ++s2) a += fn[size_t(r) * hc * H + size_t(s2) * H + hh] * v[s2];
                    a = sycl::reduce_over_group(sg, a, sycl::plus<float>());
                    if (sl == 0) red[sgi * (HM + 1) + r] = a;
                }
                sycl::group_barrier(it.get_group());
                if (l <= HM) {   // the chunk's sums: one thread per value over the sub-groups
                    float a = 0;
                    for (uint32_t g2 = 0; g2 < CH / 16; ++g2) a += red[g2 * (HM + 1) + l];
                    PT[(size_t(t) * NC + ck) * (HM + 1) + l] = a;
                }
            });
        });
        if (!pre) return;
        constexpr int WG = 256;
        if (hca2) { hc_b2(fn, scale, base, norm_w, NC); return; }
        sb("raon hc B", [&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sp(sycl::range<1>(kMaxHc + HM + 1 + kMaxHc * kMaxHc + 1), h);   // pre, summed selectors, E, rho
            h.parallel_for(sycl::nd_range<1>(size_t(T) * WG, WG), [=](sycl::nd_item<1> it) {
                const uint32_t t = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
                const float* f = I + size_t(t) * hc * H;
                if (l <= HM) {   // one thread per selector (and the sum of squares): add up the chunks
                    float a = 0;
                    for (uint32_t ck = 0; ck < NC; ++ck) a += PT[(size_t(t) * NC + ck) * (HM + 1) + l];
                    sp[kMaxHc + l] = a;
                }
                sycl::group_barrier(it.get_group());
                {   // the hc x hc maths spread over threads: E entries, pre, post; then rho; then comb
                    const float* acc = &sp[kMaxHc];
                    float* Eb = &sp[kMaxHc + HM + 1];
                    float* rhob = &sp[kMaxHc + HM + 1 + kMaxHc * kMaxHc];
                    const float rr = 1.0f / sycl::sqrt(acc[HM] / float(hc * H) + eps);
                    auto hel = [=](uint32_t i, uint32_t j) { return (i <= j ? 1.0f : i == j + 1 ? -float(j + 1) : 0.0f) / sycl::sqrt(float((j + 1) * (j + 2))); };
                    if (l < hc * hc) {   // E[i2 + hc * i] = sum_bb Hm(i2, bb) sum_j Hm(i, j) Z(j, bb)
                        const uint32_t i = l / hc, i2 = l % hc;
                        float a = 0;
                        for (uint32_t bb = 0; bb < nm; ++bb) {
                            float e1 = 0;
                            for (uint32_t j = 0; j < nm; ++j) e1 += hel(i, j) * (acc[2 * hc + j + nm * bb] * rr * scale[2] + base[2 * hc + j + nm * bb]);
                            a += hel(i2, bb) * e1;
                        }
                        Eb[i2 + hc * i] = a;
                    } else if (l < hc * hc + hc) {
                        const uint32_t i = l - hc * hc;
                        sp[i] = sigm(acc[i] * rr * scale[0] + base[i]);
                    } else if (l < hc * hc + 2 * hc) {
                        const uint32_t i = l - hc * hc - hc;
                        P[size_t(t) * hc + i] = mag * sigm(acc[hc + i] * rr * scale[1] + base[hc + i]);
                    }
                    sycl::group_barrier(it.get_group());
                    if (l == 0) {
                        float mx = -INFINITY;
                        for (uint32_t k = 0; k < hc * hc; ++k) {
                            const float id2 = (k % (hc + 1) == 0) ? 1.0f : 0.0f;
                            mx = sycl::fmax(mx, -Eb[k] / (id2 * 0.5f + 0.5f / float(hc)));
                        }
                        rhob[0] = sycl::fmax(mx, 0.0f) + 1.0f;
                    }
                    sycl::group_barrier(it.get_group());
                    if (l < hc * hc) {
                        const float id2 = (l % (hc + 1) == 0) ? 1.0f : 0.0f, chart = id2 * 0.5f + 0.5f / float(hc);
                        CB[size_t(t) * hc * hc + l] = (Eb[l] / rhob[0] + chart - id2) * sigm(scale[3]) + id2;
                    }
                }
                sycl::group_barrier(it.get_group());
                float xs = 0;
                for (uint32_t hh = l; hh < H; hh += WG) {
                    float a = 0;
                    for (uint32_t s2 = 0; s2 < hc; ++s2) a += f[size_t(s2) * H + hh] * sp[s2];
                    X[size_t(t) * H + hh] = a;
                    xs += a * a;
                }
                xs = sycl::reduce_over_group(it.get_group(), xs, sycl::plus<float>());
                const float rn = 1.0f / sycl::sqrt(xs / float(H) + neps);
                for (uint32_t hh = l; hh < H; hh += WG) {
                    const float v2 = X[size_t(t) * H + hh] * rn * norm_w[hh];
                    X[size_t(t) * H + hh] = v2;
                    X16[size_t(t) * H + hh] = sycl::half(v2);
                }
            });
        });
    }

    // build_hc_post: stream_dst = sum_src stream_src * comb[dst + hc * src] + branch * post[dst]
    void hc_post(uint32_t T) {
        const uint32_t H = c.hidden, hc = c.hc;
        float *I = inp, *B = branch, *P = post, *CB = comb;
        pf("raon L603", sycl::range<2>(T, H), [=](sycl::id<2> id) {
            const size_t t = id[0], hh = id[1];
            float old[kMaxHc];
            for (uint32_t s = 0; s < hc; ++s) old[s] = I[(t * hc + s) * H + hh];
            for (uint32_t d = 0; d < hc; ++d) {
                float a = 0;
                for (uint32_t s = 0; s < hc; ++s) a += old[s] * CB[t * hc * hc + d + hc * s];
                I[(t * hc + d) * H + hh] = a + B[t * H + hh] * P[t * hc + d];
            }
        });
    }

    // ---- RDA ---------------------------------------------------------------------------------------------------------
    std::string rda(Layer& y, uint32_t T) {
        const uint32_t H = c.hidden, di = c.d_inner(), nh = c.n_head, hd = 128, K1 = c.conv_k - 1, Kc = c.conv_k;
        std::string e;
        float* out3[3] = {q, k, v};
        RawW* w3[3] = {&y.wq, &y.wk, &y.wv};
        for (int z = 0; z < 3 && e.empty(); ++z) {
            e = mm(*w3[z], x16, H, tmp, di, T, 0, z > 0);   // one int8 copy of x16 for q, k, v and the gate
            // causal conv (width 4, the tail of earlier calls in conv_state) + silu; lanes: each row on its lane's tail
            const size_t li = size_t(&y - L.data());
            if (lanes_on() && rda_rows_on && rda_tab) {   // every row in one launch, each on its lane's tail (the same sums as below)
                float *raw = tmp, *cw = y.conv[z], *outp = out3[z];
                float* const* CT = rda_tab + (li * 2 + 1) * kMaxLaneRows;
                const size_t zo = size_t(z) * K1 * di;
                pf("raon L625 rows", sycl::range<2>(T, di), [=](sycl::id<2> id) {
                    const uint32_t rr = uint32_t(id[0]), ch = uint32_t(id[1]);
                    float* st = CT[rr] + zo;
                    float win[8];
                    for (uint32_t j = 0; j < K1; ++j) win[j] = st[size_t(j) * di + ch];
                    win[K1] = raw[size_t(rr) * di + ch];
                    float s = 0;
                    for (uint32_t j = 0; j < Kc; ++j) s += win[j] * cw[size_t(ch) * Kc + j];
                    outp[size_t(rr) * di + ch] = s / (1.0f + sycl::exp(-s));
                    for (uint32_t j = 0; j < K1; ++j) win[j] = win[j + 1];
                    for (uint32_t j = 0; j < K1; ++j) st[size_t(j) * di + ch] = win[j];
                });
                continue;
            }
            const uint32_t nrun = lanes_on() ? T : 1u;
            for (uint32_t rr = 0; rr < nrun; ++rr) {
            const uint32_t Tc = lanes_on() ? 1u : T;
            float *raw = tmp + size_t(rr) * di, *cw = y.conv[z], *outp = out3[z] + size_t(rr) * di;
            float* st = (lanes_on() ? lanes[row_lane[rr]].conv[li] : y.conv_state) + size_t(z) * K1 * di;
            pf("raon L625", sycl::range<1>(di), [=](sycl::id<1> id) {
                const uint32_t ch = uint32_t(id[0]);
                float win[8];
                for (uint32_t j = 0; j < K1; ++j) win[j] = st[size_t(j) * di + ch];
                for (uint32_t t = 0; t < Tc; ++t) {
                    win[K1] = raw[size_t(t) * di + ch];
                    float s = 0;
                    for (uint32_t j = 0; j < Kc; ++j) s += win[j] * cw[size_t(ch) * Kc + j];
                    outp[size_t(t) * di + ch] = s / (1.0f + sycl::exp(-s));
                    for (uint32_t j = 0; j < K1; ++j) win[j] = win[j + 1];
                }
                for (uint32_t j = 0; j < K1; ++j) st[size_t(j) * di + ch] = win[j];
            });
            }
        }
        if (!e.empty()) return e;
        tick("rda q/k/v + conv");
        // decay gate: f_b(f_a(x)) -> kda_gate (lower bound) or -softplus
        mv(y.f_a16, y.f_a, x, H, tmp2, c.f_rank, c.f_rank, H, T);
        mv(y.f_b16, y.f_b, tmp2, c.f_rank, tmp, di, di, c.f_rank, T);
        if (c.kda_lower_bound > -INFINITY) {
            kda_gate(Q(), tmp, y.dtb, y.A, g1, T, nh, hd, c.kda_lower_bound);
        } else {
            float *pre = tmp, *G = g1, *dtb = y.dtb, *A = y.A;
            pf("raon L648", sycl::range<1>(size_t(T) * di), [=](sycl::id<1> id) {
                const size_t i = id[0]; const uint32_t ch = uint32_t(i % di);
                const float xa = (pre[i] + dtb[ch]) * A[ch / hd];
                const float nx = -xa;
                G[i] = -(nx > 20.0f ? nx : sycl::log1p(sycl::exp(nx)));
            });
        }
        // erase gate sigmoid(max(b, -60)), write gate sigmoid(b + delta), v *= write / erase
        mv(y.brda16, y.brda, x, H, dl, 2 * nh, 2 * nh, H, T);   // dl [T][2 nh]: beta then the write gate
        {
            float *B = bt, *D = dl, *V = v;
            pf("raon L660", sycl::range<2>(T, nh), [=](sycl::id<2> id) {
                const size_t t = id[0], hh = id[1];
                const float b = D[t * 2 * nh + hh];   // the stacked matvec: beta, then the write gate
                const float wr = sigm(b + D[t * 2 * nh + nh + hh]), er = sigm(sycl::fmax(b, -60.0f));
                B[t * nh + hh] = er;
                for (uint32_t i = 0; i < hd; ++i) V[(t * nh + hh) * hd + i] *= wr / er;
            });
        }
        kda_l2norm(Q(), q, q, T * nh, hd, 1.0f / std::sqrt(float(hd)), 1e-6f);
        kda_l2norm(Q(), k, k, T * nh, hd, 1.0f, 1e-6f);
        if (auto e2 = mm(y.wg, x16, H, g2, di, T, 0, true); !e2.empty()) return e2;   // (nothing above rewrote x16 or q8buf)
        tick("rda gates, beta, l2, g2");
        if (!lanes_on()) kda_recurrence(Q(), q, k, v, g1, bt, y.S, o, 1, T, nh, hd, hd);
        else if (rda_rows_on && rda_tab) {   // lanes: every row in one launch, each on its lane's state
            const size_t li = size_t(&y - L.data());
            kda_recurrence_rows(Q(), q, k, v, g1, bt, rda_tab + (li * 2 + 0) * kMaxLaneRows, o, T, nh);
        } else {   // lanes: each row's recurrence on its lane's state
            const size_t li = size_t(&y - L.data());
            for (uint32_t rr = 0; rr < T; ++rr) {
                const size_t ro = size_t(rr) * nh * hd;
                kda_recurrence(Q(), q + ro, k + ro, v + ro, g1 + size_t(rr) * di, bt + size_t(rr) * nh, lanes[row_lane[rr]].S[li], o + ro, 1, 1, nh, hd, hd);
            }
        }
        tick("rda scan");
        // RMSNorm per head * ssm_norm, * sigmoid(g2), to f16, the output projection
        {
            float *O = o, *G2 = g2, *w = y.onorm; sycl::half* O16 = h16; const float eps = c.eps;
            pf("raon L677", sycl::nd_range<1>(size_t(T) * nh * hd, hd), [=](sycl::nd_item<1> it) {
                const size_t row = it.get_group(0); const uint32_t i = uint32_t(it.get_local_id(0));
                const float ov = O[row * hd + i];
                const float s = sycl::reduce_over_group(it.get_group(), ov * ov, sycl::plus<float>());
                const float r = 1.0f / sycl::sqrt(s / float(hd) + eps);
                O16[row * hd + i] = sycl::half(ov * r * w[i] * sigm(G2[row * hd + i]));
            });
        }
        auto eo = mm(y.wo, h16, di, branch, H, T);
        tick("rda o-norm + out");
        return eo;
    }

    // ---- MLA (absorbed, no RoPE) -------------------------------------------------------------------------------------
    static constexpr size_t kFdxSlm = size_t(576) * 48 * 2 + size_t(64) * 48 * 4 + size_t(48) * 64 * 2 + 256 * 4 + 4 * 48 * 4;
    bool mla_fdx_slm_ok() {
        static const bool ok = Q().get_device().get_info<sycl::info::device::local_mem_size>() >= kFdxSlm + 1024;
        static bool said = false;
        if (!said) { said = true; std::fprintf(stderr, "[raon1] flash decoding kernel A: %s\n", ok ? "XMX (IE_RAON_FD_XMX)" : "vector (not enough local memory for XMX)"); }
        return ok;
    }
    // Flash decoding's kernel A on the XMX units (see fd_xmx). Chunk ck of chx keys (chx = max(64, 64 * ceil(n / (64 * FDX)))):
    // keys j0 .. j1 - 1, j1 = min(n, j0 + chx), in 64-key blocks; writes the chunk's running max / sum per head to fd_m / fd_l and
    // its unnormalized O [40][512] to fd_o, the layout kernel B merges.
    void mla_fdx_a(const sycl::half* cache, const float* Qf, const float* QL, uint32_t nn, uint32_t nk, float scaling, uint32_t ngrp) {
        namespace mat = sycl::ext::oneapi::experimental::matrix;
        namespace imat = sycl::ext::intel::experimental::matrix;
        constexpr int SG = 16, TM = 8, TN = 16, TK = 16;
        constexpr uint32_t HT = 48, KB = 64, DK = 576, DV = 512, WG = 256, NH = 40, FDX = kFdxChunks;
        constexpr int CT = HT / TN, MR = HT / TM, NC = 2, DC = DV / 16, LPH = 4, KPL = KB / LPH;
        constexpr float kNegInf = -INFINITY;
        float *FM = fd_m, *FL = fd_l, *FO = fd_o;
        const int32_t* DP = d_pos;
        sb("raon mla flash A xmx", [&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> Qt(sycl::range<1>(size_t(DK) * HT), h);
            sycl::local_accessor<float, 1> St(sycl::range<1>(size_t(KB) * HT), h);
            sycl::local_accessor<sycl::half, 1> Pm(sycl::range<1>(size_t(HT) * KB), h);
            sycl::local_accessor<float, 1> red(sycl::range<1>(WG), h);
            sycl::local_accessor<float, 1> mrun(sycl::range<1>(HT), h), lrun(sycl::range<1>(HT), h), alpha(sycl::range<1>(HT), h),
                mnew(sycl::range<1>(HT), h);
            h.parallel_for(sycl::nd_range<1>(size_t(ngrp) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const uint32_t ck = uint32_t(it.get_group(0)), lid = uint32_t(it.get_local_id(0));
                const uint32_t n = uint32_t(DP[0]) + 1, chx = sycl::max(64u, (n + 64 * FDX - 1) / (64 * FDX) * 64), nck = (n + chx - 1) / chx;
                if (ck >= nck) return;   // the whole group
                const uint32_t j0 = ck * chx, j1 = sycl::min(n, j0 + chx);
                auto sg = it.get_sub_group();
                const uint32_t s = uint32_t(sg.get_group_linear_id());
                auto grp = it.get_group();
                for (uint32_t i = lid; i < HT * DK; i += WG) {   // Q^T [DK][HT]: latent query (512) | the 64 extra dims; pad heads 0
                    const uint32_t hh = i / DK, k = i % DK;
                    float v = 0.0f;
                    if (hh < NH) v = k < 512 ? QL[size_t(hh) * 512 + k] : Qf[size_t(hh) * nk + nn + (k - 512)];
                    Qt[k * HT + hh] = sycl::half(v);
                }
                if (lid < HT) { mrun[lid] = kNegInf; lrun[lid] = 0.f; }
                mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, TM, TN> acc[MR][NC];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                    for (int nc = 0; nc < NC; ++nc) mat::joint_matrix_fill(sg, acc[mr][nc], 0.0f);
                const uint32_t hh = lid % HT, jj = lid / HT;
                sycl::group_barrier(grp);
                for (uint32_t n0 = j0; n0 < j1; n0 += KB) {
                    const sycl::half* kblk = cache + size_t(n0) * DK;
                    for (uint32_t tile = s; tile < 8u * CT; tile += 16) {
                        const uint32_t rt = tile / CT, ct = tile % CT;
                        mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, TM, TN> sacc;
                        mat::joint_matrix_fill(sg, sacc, 0.0f);
                        const sycl::half* kbase = kblk + size_t(rt * TM) * DK;
#pragma unroll 4
                        for (uint32_t kk = 0; kk < DK; kk += TK) {
                            mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, TM, TK, mat::layout::row_major> a_tile;
                            mat::joint_matrix_load(sg, a_tile,
                                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                    const_cast<sycl::half*>(kbase + kk)), DK);
                            mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, TK, TN, mat::layout::row_major> b_tile;
                            mat::joint_matrix_load(sg, b_tile, Qt.template get_multi_ptr<sycl::access::decorated::no>() + kk * HT + ct * TN, HT);
                            mat::joint_matrix_mad(sg, sacc, a_tile, b_tile, sacc);
                        }
                        imat::joint_matrix_apply(sg, sacc, [&](float& v, size_t r, size_t cc) { St[(rt * TM + r) * HT + ct * TN + cc] = v; });
                    }
                    sycl::group_barrier(grp);
                    float sc[KPL];
                    float bm = kNegInf;
                    if (jj < uint32_t(LPH)) {
#pragma unroll
                        for (int r = 0; r < KPL; ++r) {
                            const uint32_t row = jj * KPL + uint32_t(r);
                            sc[r] = (n0 + row < j1) ? St[row * HT + hh] * scaling : kNegInf;
                            bm = sycl::fmax(bm, sc[r]);
                        }
                    }
                    red[lid] = bm;
                    sycl::group_barrier(grp);
                    if (lid < HT) {
                        float m8 = kNegInf;
#pragma unroll
                        for (int j = 0; j < LPH; ++j) m8 = sycl::fmax(m8, red[j * HT + lid]);
                        const float m_old = mrun[lid], m_n = sycl::fmax(m_old, m8);
                        mnew[lid] = m_n;
                        alpha[lid] = (m_old == kNegInf) ? 0.f : sycl::exp(m_old - m_n);
                    }
                    sycl::group_barrier(grp);
                    {
                        float ps = 0.f;
                        if (jj < uint32_t(LPH)) {
                            const float m_n = mnew[hh];
#pragma unroll
                            for (int r = 0; r < KPL; ++r) {
                                const uint32_t row = jj * KPL + uint32_t(r);
                                const float e = (sc[r] > kNegInf) ? sycl::exp(sc[r] - m_n) : 0.f;
                                Pm[hh * KB + row] = sycl::half(e);
                                ps += e;
                            }
                        }
                        red[lid] = ps;
                    }
                    sycl::group_barrier(grp);
                    if (lid < HT) {
                        float l8 = 0.f;
#pragma unroll
                        for (int j = 0; j < LPH; ++j) l8 += red[j * HT + lid];
                        lrun[lid] = lrun[lid] * alpha[lid] + l8;
                        mrun[lid] = mnew[lid];
                    }
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                        for (int nc = 0; nc < NC; ++nc)
                            imat::joint_matrix_apply(sg, acc[mr][nc], [&](float& v, size_t r, size_t) { v *= alpha[mr * TM + r]; });
#pragma unroll
                    for (uint32_t kk = 0; kk < KB; kk += TK) {
                        mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, TK, TN, mat::layout::row_major> b_tile[NC];
#pragma unroll
                        for (int nc = 0; nc < NC; ++nc)
                            mat::joint_matrix_load(sg, b_tile[nc],
                                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                    const_cast<sycl::half*>(kblk + size_t(kk) * DK + s * DC + nc * TN)), DK);
#pragma unroll
                        for (int mr = 0; mr < MR; ++mr) {
                            mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, TM, TK, mat::layout::row_major> a_tile;
                            mat::joint_matrix_load(sg, a_tile, Pm.template get_multi_ptr<sycl::access::decorated::no>() + (mr * TM) * KB + kk, KB);
#pragma unroll
                            for (int nc = 0; nc < NC; ++nc) mat::joint_matrix_mad(sg, acc[mr][nc], a_tile, b_tile[nc], acc[mr][nc]);
                        }
                    }
                    sycl::group_barrier(grp);
                }
                if (lid < NH) { FM[size_t(ck) * 64 + lid] = mrun[lid]; FL[size_t(ck) * 64 + lid] = lrun[lid]; }
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                    for (int nc = 0; nc < NC; ++nc)
                        imat::joint_matrix_apply(sg, acc[mr][nc], [&](float& v, size_t r, size_t cc) {
                            const uint32_t head = uint32_t(mr * TM) + uint32_t(r);
                            if (head < NH) FO[(size_t(ck) * 64 + head) * DV + s * DC + nc * TN + cc] = v;
                        });
            });
        });
    }
    // The attention of T rows of one sequence at positions p0 .. p0 + T - 1 (the latent queries in ql / q, the output in ol):
    // the GEMM path for T > 1, flash decoding or the per-head kernel for one row.
    void attend(Layer& y, uint32_t T, uint32_t p0) {
        const uint32_t nh = c.n_head, R = c.kv_rank, nr = c.rope_dims, nk = c.key_mla, nn = nk - nr;
        const uint32_t KV = R + nr;
        if (T > 1) {   // as GEMMs: S = Q K^T, causal softmax, O = P V (the latent of position j is its key's first R dims and its value)
            const uint32_t n = p0 + T, np = (n + 15) / 16 * 16, M = T * nh, cp = ctx_pad;
            {
                sycl::half *cache = y.cache, *KT = att_kt, *V = att_v;
                pf("raon L737", sycl::range<2>(np, KV), [=](sycl::id<2> id) {
                    const uint32_t j = uint32_t(id[0]), d = uint32_t(id[1]);
                    const float val = j < n ? float(cache[size_t(j) * KV + d]) : 0.0f;
                    KT[size_t(d) * np + j] = sycl::half(val);
                    if (d < R) V[size_t(j) * R + d] = sycl::half(val);
                });
                float *QL = ql, *Qf = q; sycl::half* QA = att_q;
                pf("raon L744", sycl::range<2>(M, KV), [=](sycl::id<2> id) {
                    const size_t m = id[0]; const uint32_t d = uint32_t(id[1]);
                    QA[m * KV + d] = sycl::half(d < R ? QL[m * R + d] : Qf[m * nk + nn + (d - R)]);
                });
            }
            const float scale = 1.0f / std::sqrt(float(nk));
            for (uint32_t m0 = 0; m0 < M; m0 += att_rows) {
                const uint32_t mc = std::min(att_rows, M - m0);
                gemm_fp16(Q(), att_q + size_t(m0) * KV, att_kt, att_s, mc, np, KV);
                float* S = att_s; sycl::half* P = att_p;
                constexpr int WG = 256;
                pf("raon L755", sycl::nd_range<1>(size_t(mc) * WG, WG), [=](sycl::nd_item<1> it) {
                    const size_t r = it.get_group(0); const uint32_t l = uint32_t(it.get_local_id(0));
                    const uint32_t t = uint32_t((m0 + r) / nh), valid = p0 + t + 1;
                    const float* sr = S + r * np;
                    float mx = -INFINITY;
                    for (uint32_t j = l; j < valid; j += WG) mx = sycl::fmax(mx, sr[j] * scale);
                    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                    float den = 0;
                    for (uint32_t j = l; j < valid; j += WG) den += sycl::exp(sr[j] * scale - mx);
                    den = sycl::reduce_over_group(it.get_group(), den, sycl::plus<float>());
                    const float inv = 1.0f / den;
                    for (uint32_t j = l; j < np; j += WG) P[r * np + j] = sycl::half(j < valid ? sycl::exp(sr[j] * scale - mx) * inv : 0.0f);
                });
                gemm_fp16(Q(), att_p, att_v, ol + size_t(m0) * R, mc, R, np);
            }
            (void)cp;
        } else if (flash_dec && R == 512 && nr == 64 && nh == kFdHeads && p0 + 1 > kFdMinPos) {   // one token, flash decoding (see the members)
            static bool said = false;
            if (!said) { said = true; std::fprintf(stderr, "[raon1] one-token MLA attention: flash decoding (IE_RAON_FLASH_DEC=0: the old kernel)\n"); }
            const uint32_t n = p0 + 1;
            uint32_t chn = ((n + kFdChunks - 1) / kFdChunks + 31) / 32 * 32;   // positions per chunk: whole 32-sub-chunks
            const uint32_t nck = (n + chn - 1) / chn;
            float *Qf = q, *QL = ql, *FM = fd_m, *FL = fd_l, *FO = fd_o, *OL = ol; sycl::half* cache = y.cache;
            const float scale = 1.0f / std::sqrt(float(nk));
            constexpr int WG = 256, SUB = 32, KVc = 576, Rc = 512;
            constexpr uint32_t FDC = kFdChunks;
            const uint32_t NH = nh;
            const int32_t* DP = d_pos;   // the kernels size the chunks from the card's position (the same rule as above)
            const uint32_t ngrp = recording ? FDC : nck;   // a recorded graph launches every chunk; the unused ones return
            const bool xr = fd_xmx && mla_fdx_slm_ok();
            constexpr uint32_t FDX = kFdxChunks;
            if (xr) {
                const uint32_t chx = std::max<uint32_t>(64, (n + 64 * FDX - 1) / (64 * FDX) * 64), nckx = (n + chx - 1) / chx;
                mla_fdx_a(cache, Qf, QL, nn, nk, scale, recording ? FDX : nckx);
            } else
            sb("raon mla flash A", [&](sycl::handler& h) {
                sycl::local_accessor<sycl::half, 1> ks(sycl::range<1>(SUB * KVc), h);
                sycl::local_accessor<float, 1> ps(sycl::range<1>(64 * SUB), h);
                sycl::local_accessor<float, 1> st(sycl::range<1>(3 * 64), h);   // running max, sum, rescale factor per head
                h.parallel_for(sycl::nd_range<1>(size_t(ngrp) * WG, WG), [=](sycl::nd_item<1> it) {
                    const uint32_t ck = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
                    const uint32_t n = uint32_t(DP[0]) + 1, chn = ((n + FDC - 1) / FDC + 31) / 32 * 32, nck = (n + chn - 1) / chn;
                    if (ck >= nck) return;   // the whole group
                    const uint32_t j0 = ck * chn, j1 = sycl::min(n, j0 + chn);
                    if (l < NH) { st[l] = -INFINITY; st[64 + l] = 0.0f; }
                    float acc[kFdHeads][2];   // 80 floats a thread: kept small (a big private array failed to launch here before)
                    for (uint32_t hh = 0; hh < NH; ++hh) { acc[hh][0] = 0; acc[hh][1] = 0; }
                    for (uint32_t s0 = j0; s0 < j1; s0 += SUB) {
                        const uint32_t cnt = sycl::min(uint32_t(SUB), j1 - s0);
                        sycl::group_barrier(it.get_group());
                        for (uint32_t i = l; i < cnt * KVc; i += WG) ks[i] = cache[size_t(s0) * KVc + i];
                        sycl::group_barrier(it.get_group());
                        for (uint32_t i = l; i < NH * SUB; i += WG) {   // scores: head i / SUB, position i % SUB
                            const uint32_t hh = i / SUB, jj = i % SUB;
                            float a = -INFINITY;
                            if (jj < cnt) {
                                const float* qlat = QL + size_t(hh) * Rc;
                                const float* qex = Qf + size_t(hh) * nk + nn;
                                a = 0;
                                for (uint32_t r = 0; r < Rc; ++r) a += qlat[r] * float(ks[jj * KVc + r]);
                                for (uint32_t r = 0; r < 64; ++r) a += qex[r] * float(ks[jj * KVc + Rc + r]);
                                a *= scale;
                            }
                            ps[hh * SUB + jj] = a;
                        }
                        sycl::group_barrier(it.get_group());
                        if (l < NH) {   // online softmax for head l over this sub-chunk
                            float mx = st[l];
                            for (uint32_t jj = 0; jj < cnt; ++jj) mx = sycl::fmax(mx, ps[l * SUB + jj]);
                            const float fac = sycl::exp(st[l] - mx);
                            float sum = st[64 + l] * fac;
                            for (uint32_t jj = 0; jj < SUB; ++jj) {
                                const float e = jj < cnt ? sycl::exp(ps[l * SUB + jj] - mx) : 0.0f;
                                ps[l * SUB + jj] = e;
                                sum += e;
                            }
                            st[l] = mx; st[64 + l] = sum; st[128 + l] = fac;
                        }
                        sycl::group_barrier(it.get_group());
                        for (uint32_t hh = 0; hh < NH; ++hh) {   // this thread's 2 latent dims for every head
                            const float fac = st[128 + hh];
                            float a0 = acc[hh][0] * fac, a1 = acc[hh][1] * fac;
                            for (uint32_t jj = 0; jj < cnt; ++jj) {
                                const float pv = ps[hh * SUB + jj];
                                a0 += pv * float(ks[jj * KVc + l]);
                                a1 += pv * float(ks[jj * KVc + l + WG]);
                            }
                            acc[hh][0] = a0; acc[hh][1] = a1;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if (l < NH) { FM[size_t(ck) * 64 + l] = st[l]; FL[size_t(ck) * 64 + l] = st[64 + l]; }
                    for (uint32_t hh = 0; hh < NH; ++hh) {
                        FO[(size_t(ck) * 64 + hh) * Rc + l] = acc[hh][0];
                        FO[(size_t(ck) * 64 + hh) * Rc + l + WG] = acc[hh][1];
                    }
                });
            });
            pf("raon mla flash B", sycl::nd_range<1>(size_t(NH) * WG, WG), [=](sycl::nd_item<1> it) {
                const uint32_t hh = uint32_t(it.get_group(0)), l = uint32_t(it.get_local_id(0));
                const uint32_t n = uint32_t(DP[0]) + 1;
                const uint32_t chn = xr ? sycl::max(64u, (n + 64 * FDX - 1) / (64 * FDX) * 64) : ((n + FDC - 1) / FDC + 31) / 32 * 32;
                const uint32_t nck = (n + chn - 1) / chn;
                float M = -INFINITY;
                for (uint32_t ck = 0; ck < nck; ++ck) M = sycl::fmax(M, FM[size_t(ck) * 64 + hh]);
                float L2 = 0, o0 = 0, o1 = 0;
                for (uint32_t ck = 0; ck < nck; ++ck) {
                    const float w = sycl::exp(FM[size_t(ck) * 64 + hh] - M);
                    L2 += FL[size_t(ck) * 64 + hh] * w;
                    o0 += FO[(size_t(ck) * 64 + hh) * Rc + l] * w;
                    o1 += FO[(size_t(ck) * 64 + hh) * Rc + l + WG] * w;
                }
                OL[size_t(hh) * Rc + l] = o0 / L2;
                OL[size_t(hh) * Rc + l + WG] = o1 / L2;
            });
        } else {   // one token: scores over positions 0 .. p0, softmax, mix of the latents
            static bool said_old = false;
            if (!said_old) { said_old = true; std::fprintf(stderr, "[raon1] one-token MLA attention: the per-head kernel\n"); }
            float *Qf = q, *QL = ql, *S = sc, *OL = ol; sycl::half* cache = y.cache; const int32_t* DP = d_pos;
            const uint32_t mc = max_ctx; const float scale = 1.0f / std::sqrt(float(nk));
            constexpr int WG = 256;
            pf("raon L775", sycl::nd_range<1>(size_t(T) * nh * WG, WG), [=](sycl::nd_item<1> it) {
                const size_t th = it.get_group(0); const uint32_t l = uint32_t(it.get_local_id(0));
                const size_t t = th / nh, hh = th % nh;
                const uint32_t np = uint32_t(DP[0]) + uint32_t(t) + 1;
                const float* qlat = QL + th * R;
                const float* qex = Qf + th * nk + nn;
                float* s = S + th * mc;
                float mx = -INFINITY;
                for (uint32_t u = l; u < np; u += WG) {
                    const sycl::half* kk = cache + size_t(u) * KV;
                    float a = 0;
                    for (uint32_t r = 0; r < R; ++r) a += qlat[r] * float(kk[r]);
                    for (uint32_t r = 0; r < nr; ++r) a += qex[r] * float(kk[R + r]);
                    a *= scale;
                    s[u] = a;
                    mx = sycl::fmax(mx, a);
                }
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                float den = 0;
                for (uint32_t u = l; u < np; u += WG) { const float ev = sycl::exp(s[u] - mx); s[u] = ev; den += ev; }
                den = sycl::reduce_over_group(it.get_group(), den, sycl::plus<float>());
                sycl::group_barrier(it.get_group());
                for (uint32_t r = l; r < R; r += WG) {
                    float a = 0;
                    for (uint32_t u = 0; u < np; ++u) a += s[u] * float(cache[size_t(u) * KV + r]);
                    OL[th * R + r] = a / den;
                }
                (void)hh;
            });
        }
    }
    std::string mla(Layer& y, uint32_t T) {
        const uint32_t H = c.hidden, nh = c.n_head, R = c.kv_rank, nr = c.rope_dims, nk = c.key_mla, nn = nk - nr, dv = c.value_mla;
        const uint32_t KV = R + nr, QR = c.q_rank, p0 = pos;
        if (!lanes_on() && p0 + T > max_ctx) return "raon1 gpu: past the context";
        const size_t li = size_t(&y - L.data());
        std::string e = mm(y.q_a, x16, H, tmp, QR, T);
        if (!e.empty()) return e;
        rmsnorm(tmp, QR, y.q_a_norm, nullptr, 0, h16, QR, QR, T, c.latent_eps);
        // kv_a and the gate read x16 too: before q_b, so they share q_a's int8 copy of x16 (q_b quantizes h16 over it)
        if (!(e = mm(y.kv_a, x16, H, tmp, KV, T, 0, true)).empty()) return e;        // [T][R + nr]
        rmsnorm(tmp, KV, y.kv_a_norm, tmp, KV, nullptr, 0, R, T, c.latent_eps);      // the latent normed in place
        {
            float* src = tmp; sycl::half* cache = y.cache; const int32_t* DP = d_pos;   // the position from the card (graphs)
            if (!lanes_on())
                pf("raon mla cache store", sycl::range<2>(T, KV), [=](sycl::id<2> id) { cache[(size_t(DP[0]) + id[0]) * KV + id[1]] = sycl::half(src[id[0] * KV + id[1]]); });
            else for (uint32_t rr = 0; rr < T; ++rr) {   // lanes: each row into its lane's cache at its position
                sycl::half* lc = lanes[row_lane[rr]].cache[li]; const int32_t* DPr = d_posv + rr; const float* sr = src + size_t(rr) * KV;
                pf("raon mla cache store", sycl::range<1>(KV), [=](sycl::id<1> d) { lc[size_t(DPr[0]) * KV + d[0]] = sycl::half(sr[d[0]]); });
            }
        }
        if (!(e = mm(y.gate, x16, H, k, nh * dv, T, 0, true)).empty()) return e;     // gate pre-sigmoid [T][nh*dv]
        if (!(e = mm(y.q_b, h16, QR, q, nh * nk, T)).empty()) return e;               // q [T][nh][nk] (h16: q_a normed)
        tick("mla projections");
        if (T > 1 && !lanes_on()) {   // per head: ql_h [T][R] = q_nope_h [T][nn] @ k_b_h^T [nn][R] (lanes: the row kernel below)
            const uint32_t S = maxT;
            float* Qf = q; sycl::half* A = abs_a;
            pf("raon L710", sycl::range<3>(nh, T, nn), [=](sycl::id<3> id) {
                const size_t hh = id[0], t = id[1], i = id[2];
                A[(hh * S + t) * nn + i] = sycl::half(Qf[(t * nh + hh) * nk + i]);
            });
            for (uint32_t hh = 0; hh < nh; ++hh)
                gemm_fp16(Q(), abs_a + size_t(hh) * S * nn, y.kbT + size_t(hh) * nn * R, abs_c + size_t(hh) * S * R, T, R, nn);
            float *C = abs_c, *QL = ql;
            pf("raon L717", sycl::range<3>(T, nh, R), [=](sycl::id<3> id) {
                const size_t t = id[0], hh = id[1], r = id[2];
                QL[(t * nh + hh) * R + r] = C[(hh * S + t) * R + r];
            });
        } else if (lanes_on() && T <= kMaxLaneRows) {   // lanes: each k_b row read once for every row (each row's sum in the same order)
            float *Qf = q, *KB = y.k_b, *QL = ql;
            const uint32_t TT = T;
            pf("raon L723 rows", sycl::range<2>(nh, R), [=](sycl::id<2> id) {
                const size_t hh = id[0], r = id[1];
                const float* kb = KB + (hh * R + r) * nn;
                float a[kMaxLaneRows];
                for (uint32_t t = 0; t < TT; ++t) a[t] = 0;
                for (uint32_t i = 0; i < nn; ++i) {
                    const float w = kb[i];
                    for (uint32_t t = 0; t < TT; ++t) a[t] += w * Qf[(t * nh + hh) * nk + i];
                }
                for (uint32_t t = 0; t < TT; ++t) QL[(t * nh + hh) * R + r] = a[t];
            });
        } else {   // q_nope -> latent space: ql[t][h][r] = sum_i k_b[h][r][i] q[t][h][i]
            float *Qf = q, *KB = y.k_b, *QL = ql;
            pf("raon L723", sycl::range<3>(T, nh, R), [=](sycl::id<3> id) {
                const size_t t = id[0], hh = id[1], r = id[2];
                const float* kb = KB + (hh * R + r) * nn;
                const float* qq = Qf + (t * nh + hh) * nk;
                float a = 0;
                for (uint32_t i = 0; i < nn; ++i) a += kb[i] * qq[i];
                QL[(t * nh + hh) * R + r] = a;
            });
        }
        tick("mla absorb");
        if (!lanes_on()) attend(y, T, p0);
        else {   // lanes: each row's one-token attention on its lane's cache and position
            float *q0 = q, *ql0 = ql, *ol0 = ol; int32_t* dp0 = d_pos; sycl::half* c0 = y.cache;
            for (uint32_t rr = 0; rr < T; ++rr) {
                q = q0 + size_t(rr) * nh * nk; ql = ql0 + size_t(rr) * nh * R; ol = ol0 + size_t(rr) * nh * R;
                d_pos = d_posv + rr; y.cache = lanes[row_lane[rr]].cache[li];
                attend(y, 1, row_pos[rr]);
            }
            q = q0; ql = ql0; ol = ol0; d_pos = dp0; y.cache = c0;
        }
        tick("mla attend");
        if (T > 1 && !lanes_on()) {   // per head: v_h [T][dv] = ol_h [T][R] @ v_b_h^T [R][dv], then * sigmoid(gate), to f16
            const uint32_t S = maxT;
            float* OL = ol; sycl::half* A = abs_a;
            pf("raon L809", sycl::range<3>(nh, T, R), [=](sycl::id<3> id) {
                const size_t hh = id[0], t = id[1], r = id[2];
                A[(hh * S + t) * R + r] = sycl::half(OL[(t * nh + hh) * R + r]);
            });
            for (uint32_t hh = 0; hh < nh; ++hh)
                gemm_fp16(Q(), abs_a + size_t(hh) * S * R, y.vbT + size_t(hh) * R * dv, abs_c + size_t(hh) * S * dv, T, dv, R);
            float *C = abs_c, *G = k; sycl::half* O16 = h16;
            pf("raon L816", sycl::range<3>(T, nh, dv), [=](sycl::id<3> id) {
                const size_t t = id[0], hh = id[1], d = id[2];
                const size_t oi = (t * nh + hh) * dv + d;
                O16[oi] = sycl::half(C[(hh * S + t) * dv + d] * sigm(G[oi]));
            });
        } else if (lanes_on() && T <= kMaxLaneRows) {   // lanes: each v_b row read once for every row (each row's sum in the same order)
            float *OL = ol, *VB = y.v_b, *G = k; sycl::half* O16 = h16;
            const uint32_t TT = T;
            // a sub-group per (head, dim): 16 lanes split the R latent dims (coalesced v_b / ol reads), one sum per row
            pf("raon L823 rows", sycl::nd_range<1>(size_t(nh) * dv * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t gi = it.get_group(0), hh = gi / dv, d = gi % dv;
                const uint32_t l = uint32_t(it.get_local_id(0));
                const float* vb = VB + (hh * dv + d) * R;
                float a[kMaxLaneRows];
                for (uint32_t t = 0; t < TT; ++t) a[t] = 0;
                for (uint32_t r = l; r < R; r += 16) {
                    const float w = vb[r];
                    for (uint32_t t = 0; t < TT; ++t) a[t] += w * OL[(t * nh + hh) * R + r];
                }
                auto sg = it.get_sub_group();
                for (uint32_t t = 0; t < TT; ++t) {
                    const float v2 = sycl::reduce_over_group(sg, a[t], sycl::plus<float>());
                    const size_t oi = (t * nh + hh) * dv + d;
                    if (l == 0) O16[oi] = sycl::half(v2 * sigm(G[oi]));
                }
            });
        } else {   // latent -> value per head (v_b), * sigmoid(gate), to f16
            float *OL = ol, *VB = y.v_b, *G = k; sycl::half* O16 = h16;
            pf("raon L823", sycl::range<3>(T, nh, dv), [=](sycl::id<3> id) {
                const size_t t = id[0], hh = id[1], d = id[2];
                const float* vb = VB + (hh * dv + d) * R;
                const float* ll = OL + (t * nh + hh) * R;
                float a = 0;
                for (uint32_t r = 0; r < R; ++r) a += vb[r] * ll[r];
                const size_t oi = (t * nh + hh) * dv + d;
                O16[oi] = sycl::half(a * sigm(G[oi]));
            });
        }
        auto eo = mm(y.wo, h16, nh * dv, branch, H, T);
        tick("mla v + out");
        return eo;
    }

    // The routed experts of T tokens grouped by expert: the picks' rows gathered expert-major, gate+up in one grouped XMX
    // launch (Q4_K), SiTU, down in one grouped bank launch, then each token's picks summed with their router weights.
    std::string moe_grouped(Layer& y, uint32_t T, const std::vector<int32_t>& hid, const std::vector<float>& hw, BankQ dk) {
        const uint32_t H = c.hidden, F = c.expert_ffn, K = c.top_k, P = T * K;
        std::vector<std::vector<uint32_t>> by(c.n_expert);   // picks per expert (pick = t * K + k)
        for (uint32_t p = 0; p < P; ++p) by[uint32_t(hid[p])].push_back(p);
        std::vector<int32_t> rowof(P), tok(P), job;
        std::vector<float> w(P);
        uint32_t row = 0;
        for (uint32_t ex = 0; ex < c.n_expert; ++ex) {
            const auto& v = by[ex];
            for (uint32_t i = 0; i < v.size(); i += 16) {
                const uint32_t n = std::min<uint32_t>(16, uint32_t(v.size()) - i);
                job.insert(job.end(), {int32_t(row + i), int32_t(n), int32_t(ex), int32_t(row + i)});
            }
            for (uint32_t i = 0; i < v.size(); ++i) { tok[row + i] = int32_t(v[i] / K); rowof[v[i]] = int32_t(row + i); }
            row += uint32_t(v.size());
        }
        for (uint32_t p = 0; p < P; ++p) w[p] = hw[p];
        const uint32_t J = uint32_t(job.size() / 4);
        Q().memcpy(jobs, job.data(), job.size() * 4);
        Q().memcpy(ptok, tok.data(), P * 4);
        Q().memcpy(prow, rowof.data(), P * 4);
        Q().memcpy(pw, w.data(), P * 4);
        {
            sycl::half *A = amega, *X = x16; int32_t* tk = ptok;
            pf("raon L864", sycl::range<2>(P, H), [=](sycl::id<2> i) { A[i[0] * H + i[1]] = X[size_t(tk[i[0]]) * H + i[1]]; });
        }
        const uint64_t gslot = uint64_t(y.gate_e.N) * y.gate_e.col_bytes, uoff = uint64_t(y.up_e.d - y.gate_e.d);
        if (gateup_dpas && F % 16 == 0 && H % 256 == 0) {   // the jobs above: {first row, rows <= 16, expert, first output row}
            quantize_q8_1s(Q(), amega, aq8s, uint64_t(P) * H);
            gemv_q4_K_q8d_grouped_tiles(Q(), aq8s, y.gate_e.d, gslot, 0, uoff, jobs, gg16, uu16, H, F, J);
        } else
        gemm_q4_K_xmx_grouped(Q(), amega, y.gate_e.d, gslot, 0, uoff, jobs, gg16, uu16, H, F, J);
        {
            sycl::half *G = gg16, *U = uu16, *Hh = hh16; const float be = c.situ_beta, lb = c.situ_linear_beta;
            pf("raon L870", sycl::range<1>(size_t(P) * F), [=](sycl::id<1> i) {
                const float gv = float(G[i]), uv = float(U[i]);
                const float act = be * sycl::tanh(gv / be) * sigm(gv);
                Hh[i] = sycl::half(act * (lb > 0 ? lb * sycl::tanh(uv / lb) : uv));
            });
        }
        const uint64_t dslot = uint64_t(y.down_e.N) * y.down_e.col_bytes;
        if (down_dpas && y.down_soa && H % 16 == 0) {   // the jobs above: rows of hh16 (expert-major) -> the same rows of dd16
            if (!raon1_down_soa_f16d_tiles(Q(), y.down_e.dt, hh16, y.down_e.d, dslot, jobs, dd16, F, H, J)) return "raon1 gpu: dpas down";
            float* B = branch; sycl::half* D = dd16; int32_t* ro = prow; float* pwv = pw;
            pf("raon L905", sycl::range<2>(T, H), [=](sycl::id<2> i) {
                const size_t t = i[0], hh = i[1];
                float a = 0;
                for (uint32_t k = 0; k < K; ++k) a += pwv[t * K + k] * float(D[size_t(ro[t * K + k]) * H + hh]);
                B[t * H + hh] += a;
            });
            return {};
        }
        if (down_f16 && T >= kDownF16MinT && (y.down_e.dt == DType::kQ8_0 || y.down_e.dt == DType::kQ5_0)) {
            if (!edn16) {
                edn16 = dev<sycl::half>(size_t(c.n_expert) * F * H);
                if (!edn16) return "raon1 gpu: out of device memory (f16 down slots; IE_RAON_DOWN_F16=0 runs without them)";
            }
            uint32_t r0 = 0;
            for (uint32_t ex = 0; ex < c.n_expert; ++ex) {   // the rows are expert-major (by[] above)
                const uint32_t m = uint32_t(by[ex].size());
                if (m) {
                    sycl::half* dn = edn16 + size_t(ex) * F * H;
                    if (!(y.down_soa ? raon1_down_soa_to_kn(Q(), y.down_e.dt, y.down_e.d + ex * dslot, dn, F, H)
                                     : dequant_q8q5_to_kn(Q(), y.down_e.dt, y.down_e.d + ex * dslot, dn, F, H))) return "raon1 gpu: f16 down decode";
                    // rows r0 .. r0 + m; the tile overrun (< 8 rows) lands in the next expert's rows, written after it
                    gemm_fp16(Q(), hh16 + size_t(r0) * F, dn, ed32 + size_t(r0) * H, m, H, F);
                }
                r0 += m;
            }
            float* B = branch; float* D = ed32; int32_t* ro = prow; float* pwv = pw;
            pf("raon L894", sycl::range<2>(T, H), [=](sycl::id<2> i) {
                const size_t t = i[0], hh = i[1];
                float a = 0;
                for (uint32_t k = 0; k < K; ++k) a += pwv[t * K + k] * D[size_t(ro[t * K + k]) * H + hh];
                B[t * H + hh] += a;
            });
            return {};
        }
        if (y.down_soa) {   // one job a row: row r (expert-major) reads SiTU row r and writes dd16 row r
            std::vector<int32_t> j3(size_t(P) * 3);
            uint32_t r = 0;
            for (uint32_t ex = 0; ex < c.n_expert; ++ex)
                for (size_t i = 0; i < by[ex].size(); ++i, ++r) { j3[3 * r] = int32_t(r); j3[3 * r + 1] = int32_t(ex); j3[3 * r + 2] = int32_t(r); }
            Q().memcpy(jobs3, j3.data(), j3.size() * 4);
            quantize_q8_1(Q(), hh16, dq8T, P * F);
            if (!raon1_down_soa_grouped(Q(), y.down_e.dt, dq8T, y.down_e.d, dslot, jobs3, dd16, H, F, H, P)) return "raon1 gpu: soa down";
        } else
        qwen4_bank_gemv_grouped_tiles(Q(), dk, hh16, y.down_e.d, dslot, 0, 0, jobs, dd16, nullptr, F, H, J, 1);
        {
            float* B = branch; sycl::half* D = dd16; int32_t* ro = prow; float* pwv = pw;
            pf("raon L905", sycl::range<2>(T, H), [=](sycl::id<2> i) {
                const size_t t = i[0], hh = i[1];
                float a = 0;
                for (uint32_t k = 0; k < K; ++k) a += pwv[t * K + k] * float(D[size_t(ro[t * K + k]) * H + hh]);
                B[t * H + hh] += a;
            });
        }
        return {};
    }

    // SiTU FFN of T rows of x16: gate / up -> situ -> down, into Y (f32 [T][H]); the matrices' slices at the offsets.
    std::string situ_ffn(const RawW& gw, const RawW& uw, const RawW& dw, const sycl::half* X16, uint32_t T, float* Y,
                         uint64_t go = 0, uint64_t uo = 0, uint64_t dof = 0) {
        const uint32_t F = gw.N, H = c.hidden;
        std::string e = mm(gw, X16, H, q, F, T, go);
        if (e.empty()) e = mm(uw, X16, H, k, F, T, uo, true);
        if (!e.empty()) return e;
        float *G = q, *U = k; sycl::half* A16 = h16; const float be = c.situ_beta, lb = c.situ_linear_beta;
        pf("raon L923", sycl::range<1>(size_t(T) * F), [=](sycl::id<1> i) {
            const float gv = G[i], uv = U[i];
            const float act = be * sycl::tanh(gv / be) * sigm(gv);
            A16[i] = sycl::half(act * (lb > 0 ? lb * sycl::tanh(uv / lb) : uv));
        });
        return mm(dw, h16, F, Y, H, T, dof);
    }

    // One token for each of B distinct lanes (B <= kMaxLaneRows) in one step: weights read once for all rows, the state parts per
    // row on each lane's buffers. logits: [B][vocab]; l_out as forward's (B rows). Each lane's position advances by one.
    std::string forward_lanes(const int32_t* ids, const uint32_t* ln, uint32_t B, float alpha, std::vector<float>* logits,
                              std::vector<float>* l_out, const float* x_in = nullptr, std::vector<float>* x_out = nullptr) {
        if (B == 0 || B > kMaxLaneRows) return "raon1 gpu: 1 .. 16 lanes a step";
        lanes[cur_lane].pos = pos;
        std::vector<int32_t> hp(B);
        for (uint32_t r = 0; r < B; ++r) {
            if (ln[r] >= lanes.size()) return "raon1 gpu: no lane " + std::to_string(ln[r]);
            for (uint32_t r2 = 0; r2 < r; ++r2) if (ln[r2] == ln[r]) return "raon1 gpu: a lane twice in one step";
            if (lanes[ln[r]].pos + 1 > max_ctx) return "raon1 gpu: lane " + std::to_string(ln[r]) + " past the context";
            hp[r] = int32_t(lanes[ln[r]].pos);
        }
        if (!d_posv) { d_posv = dev<int32_t>(kMaxLaneRows); if (!d_posv) return "raon1 gpu: out of device memory (lane positions)"; }
        if (logits && has_head() && !ylog16) {
            ylog16 = dev<sycl::half>(size_t(kMaxLaneRows) * c.vocab); lg_rows = dev<float>(size_t(kMaxLaneRows) * c.vocab);
            if (!ylog16 || !lg_rows) return "raon1 gpu: out of device memory (lane logits)";
        }
        Q().memcpy(d_posv, hp.data(), B * 4).wait();
        if (rda_rows_on) {
            const size_t nt = L.size() * 2 * kMaxLaneRows;
            if (!rda_tab) { rda_tab = dev<float*>(nt); if (!rda_tab) return "raon1 gpu: out of device memory (lane state table)"; }
            std::vector<float*> ht(nt, nullptr);
            for (size_t l = 0; l < L.size(); ++l)
                for (uint32_t r = 0; r < B; ++r) {
                    ht[(l * 2 + 0) * kMaxLaneRows + r] = lanes[ln[r]].S[l];
                    ht[(l * 2 + 1) * kMaxLaneRows + r] = lanes[ln[r]].conv[l];
                }
            Q().memcpy(rda_tab, ht.data(), nt * sizeof(float*)).wait();
        }
        row_lane.assign(ln, ln + B);
        row_pos.assign(hp.begin(), hp.end());
        const std::string e = forward(ids, B, alpha, logits, l_out, nullptr, x_in, x_out);
        row_lane.clear(); row_pos.clear();
        if (!e.empty()) return e;
        for (uint32_t r = 0; r < B; ++r) lanes[ln[r]].pos += 1;
        pos = lanes[cur_lane].pos;
        return {};
    }
    // Every MoE layer takes the one-token path that keeps the expert ids on the card (no host wait inside a step).
    bool all_moe_on_card() const {
        BankQ dk;
        for (uint32_t l = 0; l < n_run; ++l) {
            if (!c.is_moe(l0 + l)) continue;
            const Layer& y = L[l];
            if (!(y.gate_e.dt == DType::kQ4_K && y.up_e.dt == DType::kQ4_K && y.gate_e.N % 64 == 0 && c.hidden % 256 == 0 &&
                  qwen4_bank_kind(y.down_e.dt, y.down_e.K, dk) && eq8)) return false;
        }
        return true;
    }
    // x_in: the streams [T][hc][hidden] from the previous stage of a split instead of the embedding (needed when l0 > 0);
    // x_out: the streams after this object's last layer (its final post-mix done), for the next stage.
    std::string forward(const int32_t* ids, uint32_t T, float alpha, std::vector<float>* logits, std::vector<float>* lout,
                        std::vector<int32_t>* experts, const float* x_in = nullptr, std::vector<float>* x_out = nullptr) {
        if (T == 0) return "raon1 gpu: no tokens";
        if (l0 > 0 && !x_in) return "raon1 gpu: a later stage of a split needs the previous stage's streams";
        if (!lanes_on() && pos + T > max_ctx) return "raon1 gpu: past the context";
        if (auto e = ensure_scratch(T); !e.empty()) return e;
        const uint32_t H = c.hidden, hc = c.hc;
        // embedding rows from the mmapped file, every stream = the row (a later stage: the previous stage's streams)
        if (x_in) alloc->h2d(inp, x_in, size_t(T) * hc * H * 4);
        else {
            const GgufTensorInfo* te = g->find_tensor("token_embd.weight");
            if (!te || te->dtype != DType::kQ4_K) return "raon1 gpu: token_embd is not Q4_K";
            const uint64_t rb = te->nbytes / te->shape[1];
            std::vector<float> h(size_t(T) * hc * H), row(H);
            for (uint32_t t = 0; t < T; ++t) {
                if (ids[t] < 0 || uint32_t(ids[t]) >= c.vocab) return "raon1 gpu: token id out of range";
                ref::dequant_q4_K_buffer(te->data + uint64_t(ids[t]) * rb, H, row.data());
                for (uint32_t s = 0; s < hc; ++s) std::memcpy(&h[(size_t(t) * hc + s) * H], row.data(), H * 4);
            }
            alloc->h2d(inp, h.data(), h.size() * 4);
        }
        if (lout) lout->assign(size_t(n_run) * T * hc * H, 0.0f);
        // IE_RAON_FUSED_DUMP=1 (a check): keep the fused mHC kernels and fill only the last layer's slot of l_out (after the
        // final post-mix); the other slots stay 0
        static const bool fused_dump = [] { const char* v = std::getenv("IE_RAON_FUSED_DUMP"); return v && *v == '1'; }();
        const bool fuse_ok = hc_fusable() && (!lout || fused_dump);
        if (experts) experts->assign(size_t(n_run) * T * c.top_k, -1);
        std::vector<int32_t> hid(size_t(T) * c.top_k);
        std::vector<float> hw(size_t(T) * c.top_k);
        if (prof) { Q().wait(); prof_t = std::chrono::steady_clock::now(); }
        Q().fill(d_pos, int32_t(pos), 1);
        const bool head = logits && has_head();
        if (head) logits->assign(size_t(lanes_on() ? T : 1) * c.vocab, 0.0f);
        // the layers, the last post-mix and the head (to lg_all): run now, or recorded once and replayed (IE_RAON_GRAPH)
        // (IE_RAON_FUSED_DUMP=1, a check: the graph runs and the expert dump stays -1, its read-back would wait inside the step)
        const bool graph = graph_on && T == 1 && !lanes_on() && (!experts || fused_dump) && (!lout || fuse_ok) && !prof && !check_each &&
                           !g_profiler && all_moe_on_card();
        if (graph) experts = nullptr;
        auto body = [&]() -> std::string {
        for (uint32_t l = 0; l < n_run; ++l) {
            Layer& y = L[l];
            std::string e;
            const std::string at = " (layer " + std::to_string(l0 + l) + ")";
            const bool fuse = fuse_ok;   // a per-layer dump needs each layer's post-mix done at its end
            try {
                if (fuse) hc_fused(l > 0, y.hc_fn[0], y.hc_scale[0], y.hc_base[0], y.attn_norm, T);   // the previous layer's FFN post-mix first
                else { hc_pre(y.hc_fn[0], y.hc_scale[0], y.hc_base[0], T); rmsnorm(x, H, y.attn_norm, x, H, x16, H, H, T, c.eps); }
                check();
            }
            catch (const sycl::exception& ex) { return std::string("raon1 gpu: hc_pre / attn_norm") + at + ": " + ex.what(); }
            tick("mhc + norms");
            try { e = c.is_mla[l0 + l] ? mla(y, T) : rda(y, T); check(); }
            catch (const sycl::exception& ex) { return std::string(c.is_mla[l0 + l] ? "raon1 gpu: mla" : "raon1 gpu: rda") + at + ": " + ex.what(); }
            if (!e.empty()) return e;
            try {
                if (fuse) hc_fused(true, y.hc_fn[1], y.hc_scale[1], y.hc_base[1], y.ffn_norm, T);
                else { hc_post(T); hc_pre(y.hc_fn[1], y.hc_scale[1], y.hc_base[1], T); rmsnorm(x, H, y.ffn_norm, x, H, x16, H, H, T, c.eps); }
                check();
            }
            catch (const sycl::exception& ex) { return std::string("raon1 gpu: hc_post / hc_pre / ffn_norm") + at + ": " + ex.what(); }
            tick("mhc + norms");
            try {
            if (!c.is_moe(l0 + l)) {
                if (!(e = situ_ffn(y.gt, y.up, y.down, x16, T, branch)).empty()) return e;
                tick("dense ffn");
            } else {
                glm5_router_logits(Q(), x, y.gate_inp, rl, T, H, c.n_expert);
                glm5_router_topk(Q(), rl, y.probs_b, ti, tw, c.n_expert, c.top_k, c.expert_scale, T);
                if (!(e = situ_ffn(y.gate_s, y.up_s, y.down_s, x16, T, branch)).empty()) return e;
                tick("moe router + shared");
                BankQ dk1;
                if ((T == 1 || (lanes_on() && eq8)) && y.gate_e.dt == DType::kQ4_K && y.up_e.dt == DType::kQ4_K && y.gate_e.N % 64 == 0 && H % 256 == 0 &&
                    qwen4_bank_kind(y.down_e.dt, y.down_e.K, dk1)) {
                    // one token: the expert ids stay on the card. A one-item kernel writes the job lists (gate+up: every job
                    // reads the step's activation row 0; down: job k reads SiTU row k), then one grouped launch each.
                    const uint32_t K = c.top_k, F = c.expert_ffn, PK = T * K;   // PK picks (lanes: T rows of K)
                    int32_t *I = ti, *Jg = jobs, *Jd = jobs + 4 * K, *J3 = jobs + 8 * K;
                    if (eq8) {   // single-row kernels: jobs {row, slot, out row}; gate+up W4A8 in one launch, down A16 grouped GEMV
                        st("raon expert jobs", [=] { for (uint32_t k = 0; k < PK; ++k) { J3[3 * k] = int32_t(k / K); J3[3 * k + 1] = I[k]; J3[3 * k + 2] = int32_t(k); } });
                        quantize_q8_1(Q(), x16, eq8, uint64_t(T) * H);
                        const uint64_t gslot = uint64_t(y.gate_e.N) * y.gate_e.col_bytes, uoff = uint64_t(y.up_e.d - y.gate_e.d);
                        gemv_q4_K_q8_grouped_dual(Q(), eq8, y.gate_e.d, gslot, 0, uoff, J3, gg16, uu16, H, F, PK);
                        {
                            sycl::half *G = gg16, *U = uu16, *Hh = hh16; const float be = c.situ_beta, lb = c.situ_linear_beta;
                            pf("raon expert situ", sycl::range<1>(size_t(PK) * F), [=](sycl::id<1> i) {
                                const float gv = float(G[i]), uv = float(U[i]);
                                Hh[i] = sycl::half(be * sycl::tanh(gv / be) * sigm(gv) * (lb > 0 ? lb * sycl::tanh(uv / lb) : uv));
                            });
                        }
                        const uint64_t dslot = uint64_t(y.down_e.N) * y.down_e.col_bytes;
                        quantize_q8_1(Q(), hh16, dq8, PK * F);   // the picks' SiTU rows, F % 32 == 0: row p = blocks p*F/32 ..
                        if (y.down_soa) { if (!raon1_down_soa_grouped(Q(), y.down_e.dt, dq8, y.down_e.d, dslot, J3, dd16, H, F, H, PK)) return "raon1 gpu: soa down"; }
                        else if (!down_q8 || !raon1_down_q8_grouped(Q(), y.down_e.dt, dq8, y.down_e.d, dslot, J3, dd16, H, F, H, PK))
                            qwen4_bank_gemv_grouped(Q(), dk1, hh16, y.down_e.d, dslot, 0, J3, dd16, H, F, H, PK);
                    } else {
                    st("raon L993", [=] {
                        for (uint32_t k = 0; k < K; ++k) {
                            Jg[4 * k] = 0; Jg[4 * k + 1] = 1; Jg[4 * k + 2] = I[k]; Jg[4 * k + 3] = int32_t(k);
                            Jd[4 * k] = int32_t(k); Jd[4 * k + 1] = 1; Jd[4 * k + 2] = I[k]; Jd[4 * k + 3] = int32_t(k);
                        }
                    });
                    const uint64_t gslot = uint64_t(y.gate_e.N) * y.gate_e.col_bytes, uoff = uint64_t(y.up_e.d - y.gate_e.d);
                    gemm_q4_K_xmx_grouped(Q(), x16, y.gate_e.d, gslot, 0, uoff, Jg, gg16, uu16, H, F, K);
                    {
                        sycl::half *G = gg16, *U = uu16, *Hh = hh16; const float be = c.situ_beta, lb = c.situ_linear_beta;
                        pf("raon L1003", sycl::range<1>(size_t(K) * F), [=](sycl::id<1> i) {
                            const float gv = float(G[i]), uv = float(U[i]);
                            Hh[i] = sycl::half(be * sycl::tanh(gv / be) * sigm(gv) * (lb > 0 ? lb * sycl::tanh(uv / lb) : uv));
                        });
                    }
                    const uint64_t dslot = uint64_t(y.down_e.N) * y.down_e.col_bytes;
                    if (y.down_soa) return "raon1 gpu: the reordered down experts need the one-row expert kernels";
                    qwen4_bank_gemv_grouped_tiles(Q(), dk1, hh16, y.down_e.d, dslot, 0, 0, Jd, dd16, nullptr, F, H, K, 1);
                    }
                    {
                        float *B = branch, *W = tw; sycl::half* D = dd16;
                        pf("raon L1012", sycl::range<2>(T, H), [=](sycl::id<2> i) {   // (lanes: per row)
                            const size_t t = i[0];
                            float a = 0;
                            for (uint32_t k = 0; k < K; ++k) a += W[t * K + k] * float(D[(t * K + k) * H + i[1]]);
                            B[t * H + i[1]] += a;
                        });
                    }
                    if (experts) {   // a debug dump only: the ids to the host
                        std::vector<int32_t> h1(K);
                        Q().memcpy(h1.data(), ti, K * 4).wait();
                        for (uint32_t k = 0; k < K; ++k) (*experts)[size_t(l) * c.top_k + k] = h1[k];
                    }
                    tick("moe experts");
                    if (y.steer && alpha != 0.0f) {
                        float *B = branch, *S = y.steer;
                        pf("raon L1026", sycl::range<1>(H), [=](sycl::id<1> i) { B[i] += S[i] * alpha; });
                    }
                    if (!fuse) hc_post(T);   // fused: the next fused kernel (or the one after the last layer) does it
                    check();
                    if (lout) Q().memcpy(lout->data() + size_t(l) * T * hc * H, inp, size_t(T) * hc * H * 4);
                    continue;
                }
                Q().memcpy(hid.data(), ti, hid.size() * 4);
                Q().memcpy(hw.data(), tw, hw.size() * 4);
                Q().wait();
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t kk = 0; kk < c.top_k; ++kk) {
                        const uint32_t ex = uint32_t(hid[size_t(t) * c.top_k + kk]);
                        if (ex >= c.n_expert) return "raon1 gpu: router picked an expert out of range";
                        if (experts) (*experts)[(size_t(l) * T + t) * c.top_k + kk] = int32_t(ex);
                    }
                BankQ dk;
                const bool grouped = T > 1 && y.gate_e.dt == DType::kQ4_K && y.up_e.dt == DType::kQ4_K && y.gate_e.N % 64 == 0 &&
                                     H % 256 == 0 && qwen4_bank_kind(y.down_e.dt, y.down_e.K, dk);
                if (grouped) { if (!(e = moe_grouped(y, T, hid, hw, dk)).empty()) return e; }
                else for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t kk = 0; kk < c.top_k; ++kk) {
                        const uint32_t ex = uint32_t(hid[size_t(t) * c.top_k + kk]);
                        const uint64_t go = uint64_t(ex) * y.gate_e.N * y.gate_e.col_bytes;
                        const uint64_t uo = uint64_t(ex) * y.up_e.N * y.up_e.col_bytes;
                        const uint64_t dof = uint64_t(ex) * y.down_e.N * y.down_e.col_bytes;
                        if (y.down_soa) return "raon1 gpu: the reordered down experts need the grouped expert path";
                        if (!(e = situ_ffn(y.gate_e, y.up_e, y.down_e, x16 + size_t(t) * H, 1, ye, go, uo, dof)).empty()) return e;
                        float *B = branch + size_t(t) * H, *Yv = ye; const float wv = hw[size_t(t) * c.top_k + kk];
                        pf("raon L1054", sycl::range<1>(H), [=](sycl::id<1> i) { B[i] += wv * Yv[i]; });
                    }
                tick("moe experts");
                if (y.steer && alpha != 0.0f) {
                    float *B = branch, *S = y.steer;
                    pf("raon L1059", sycl::range<2>(T, H), [=](sycl::id<2> i) { B[i[0] * H + i[1]] += S[i[1]] * alpha; });
                }
            }
            if (!fuse) hc_post(T);
            check();
            } catch (const sycl::exception& ex) { return std::string("raon1 gpu: ffn / hc_post") + at + ": " + ex.what(); }
            if (lout && !fuse_ok) Q().memcpy(lout->data() + size_t(l) * T * hc * H, inp, size_t(T) * hc * H * 4);
        }
        if (fuse_ok) hc_fused(true, nullptr, nullptr, nullptr, nullptr, T);   // the last layer's FFN post-mix
        tick("mhc + norms");
        if (head && lanes_on()) {   // lanes: every row's logits
            if (!output.c_lo || !ylog16) return "raon1 gpu: lanes need the c32 head";
            float *I = inp, *X = x;
            pf("raon head rows mean", sycl::range<2>(T, H), [=](sycl::id<2> i) {
                float a = 0;
                for (uint32_t s = 0; s < hc; ++s) a += I[(i[0] * hc + s) * H + i[1]];
                X[i[0] * H + i[1]] = a * (1.0f / float(hc));
            });
            rmsnorm(x, H, out_norm, nullptr, 0, x16, H, H, T, c.eps);
            quantize_q8_1(Q(), x16, q8rows, uint64_t(T) * output.K); q8_from = nullptr;
            gemv_q6k_c32_q8(Q(), q8rows, output.c_lo, static_cast<const uint8_t*>(output.c_hi), static_cast<const int8_t*>(output.c_sc),
                            static_cast<const uint16_t*>(output.c_d), ylog16, output.K, output.N, T);
            to32(ylog16, lg_rows, size_t(T) * c.vocab);
        } else if (head) {
            // the mean of the streams (last token), the final norm, the head
            float *I = inp + size_t(T - 1) * hc * H, *X = x;
            pf("raon L1086", sycl::range<1>(H), [=](sycl::id<1> i) {
                float a = 0;
                for (uint32_t s = 0; s < hc; ++s) a += I[s * H + i[0]];
                X[i] = a * (1.0f / float(hc));
            });
            rmsnorm(x, H, out_norm, nullptr, 0, x16, H, H, 1, c.eps);
            if (output.c_lo) {   // the head on the c32 int-dot GEMV
                quantize_q8_1(Q(), x16, q8buf, output.K); q8_from = nullptr;
                gemv_q6k_c32_q8(Q(), q8buf, output.c_lo, static_cast<const uint8_t*>(output.c_hi), static_cast<const int8_t*>(output.c_sc),
                                static_cast<const uint16_t*>(output.c_d), y16, output.K, output.N, 1);
            } else if (auto e = gemv_raw(Q(), x16, output, 0, y16); !e.empty()) return e;
            to32(y16, lg_all, c.vocab);
        }
        return {};
        };
        if (!graph) { if (auto e = body(); !e.empty()) return e; }
        else {
            namespace sx = sycl::ext::oneapi::experimental;
            if (graph_gen != scratch_gen) { Q().wait(); graphs.clear(); graph_seen.clear(); graph_gen = scratch_gen; }
            const auto key = std::make_tuple(flash_dec && pos + 1 > kFdMinPos, alpha, head, cur_lane);   // (a lane's own buffers)
            auto it = graphs.find(key);
            if (it == graphs.end() && graph_seen[key]++ == 0) {   // first step with this key: launched one by one
                if (auto e = body(); !e.empty()) return e;
            } else if (it == graphs.end()) {
                sx::command_graph<sx::graph_state::modifiable> gr(Q().get_context(), Q().get_device());
                std::string e;
                gr.begin_recording(Q());
                recording = true;
                try { e = body(); } catch (const sycl::exception& ex) { e = std::string("raon1 gpu: recording the step: ") + ex.what(); }
                recording = false;
                gr.end_recording(Q());
                if (!e.empty()) return e;
                it = graphs.emplace(key, gr.finalize()).first;
                static bool said = false;
                if (!said) { said = true; std::fprintf(stderr, "[raon1] one-token steps: SYCL command graph (IE_RAON_GRAPH=0: launched one by one)\n"); }
            }
            if (it != graphs.end()) Q().ext_oneapi_graph(it->second);
        }
        if (lout && fuse_ok) Q().memcpy(lout->data() + size_t(n_run - 1) * T * hc * H, inp, size_t(T) * hc * H * 4).wait();
        if (prof && T > 1) {
            double tot = 0;
            for (const auto& [k2, v2] : prof_ms) tot += v2;
            std::fprintf(stderr, "[raon1 prof] %u tokens, %.1f ms in the layers:\n", T, tot);
            for (const auto& [k2, v2] : prof_ms) std::fprintf(stderr, "  %-26s %9.1f ms %5.1f %%\n", k2.c_str(), v2, 100.0 * v2 / tot);
            prof_ms.clear();
        } else if (prof && ++prof_dec_n == 32) {   // one-token calls: the sums of 32 steps
            double tot = 0;
            for (const auto& [k2, v2] : prof_ms) tot += v2;
            std::fprintf(stderr, "[raon1 prof] 32 decode steps, %.2f ms a step in the layers:\n", tot / 32);
            for (const auto& [k2, v2] : prof_ms) std::fprintf(stderr, "  %-26s %8.3f ms %5.1f %%\n", k2.c_str(), v2 / 32, 100.0 * v2 / tot);
            prof_ms.clear();
            prof_dec_n = 0;
        }
        if (head) Q().memcpy(logits->data(), lanes_on() ? lg_rows : lg_all, size_t(lanes_on() ? T : 1) * c.vocab * 4).wait();
        if (x_out) { x_out->resize(size_t(T) * hc * H); Q().memcpy(x_out->data(), inp, x_out->size() * 4).wait(); }
        Q().wait();
        if (!lanes_on()) pos += T;
        return {};
    }
};

Raon1Gpu::Raon1Gpu() : p_(std::make_unique<Impl>()) {}
Raon1Gpu::~Raon1Gpu() = default;
std::string Raon1Gpu::load(DeviceAllocator& a, const GgufReader& g, const Raon1Config& c, uint32_t max_ctx, uint32_t n_layers,
                           uint32_t first_layer) {
    return p_->load(a, g, c, max_ctx, n_layers, first_layer);
}
void Raon1Gpu::reset() { p_->reset(); }
uint32_t Raon1Gpu::add_lanes(uint32_t n) { return p_->add_lanes(n); }
void Raon1Gpu::select_lane(uint32_t i) { p_->select_lane(i); }
uint32_t Raon1Gpu::lane() const noexcept { return p_->cur_lane; }
uint32_t Raon1Gpu::lane_count() const noexcept { return uint32_t(p_->lanes.size()); }
std::string Raon1Gpu::forward_lanes(const int32_t* ids, const uint32_t* lanes, uint32_t B, float alpha, std::vector<float>* logits,
                                    std::vector<float>* l_out, const float* x_in, std::vector<float>* x_out) {
    return p_->forward_lanes(ids, lanes, B, alpha, logits, l_out, x_in, x_out);
}
uint32_t Raon1Gpu::pos() const noexcept { return p_->pos; }
uint64_t Raon1Gpu::device_bytes() const noexcept { return p_->bytes; }
std::string Raon1Gpu::forward(const int32_t* ids, uint32_t T, float alpha, std::vector<float>* logits, std::vector<float>* l_out,
                              std::vector<int32_t>* experts, const float* x_in, std::vector<float>* x_out) {
    return p_->forward(ids, T, alpha, logits, l_out, experts, x_in, x_out);
}
uint32_t Raon1Gpu::first_layer() const noexcept { return p_->l0; }
uint32_t Raon1Gpu::layer_count() const noexcept { return p_->n_run; }

}  // namespace ie
