// src/model/dense_dispatch.hpp — P2 internal: upload + GEMV dispatch helpers
// for the dense-model path (DenseModel).
//
// COPIED from src/model/qwen36.cpp's anonymous namespace (lines 168-392 at
// commit b2def5c): upload<T>, upload_quant (renamed upload_quant_dense),
// gemv_q, q8_decode_enabled, gemv_q_i8, gemv_q_T.  Deliberate duplication
// per the P2 iron rule — the crown file (qwen36.cpp) stays byte-identical;
// a dedup refactor is allowed only AFTER P2 ships, with a full crown A/B.
//
// TWO deliberate changes vs the qwen36.cpp originals:
//   1. gemv_q / gemv_q_T grow a DType::kF16 branch — gemv_fp16 at T==1,
//      gemm_fp16 + cast_fp32_to_fp16 at T>1 (B is the load-time transposed
//      [K,N] copy; fp32 C scratch exactly like the E1 dequant path).
//   2. HARD-FAIL dtype policy: upload_quant_dense accepts ONLY
//      {Q4_K, Q6_K, F16}.  Anything else (Q8_0, Q5_K, Q4_0, ...) returns a
//      load error naming the tensor and dtype.  This kills qwen36.cpp's
//      silent-garbage failure mode (upload accepted Q8_0/Q5_K but gemv_q
//      returned an empty event for them) for the new path.
//
// F16 upload performs a host transpose: GGUF stores F16 weights [N, K]
// row-major (ggml: shape[0] = K = contiguous dim); we store [K, N] so that
// gemv_fp16 lanes read consecutive n (coalesced) and gemm_fp16 consumes the
// buffer directly as B.
//
// This header is internal to src/model/dense_transformer.cpp.

#pragma once

#include "ie/dense_transformer.hpp"
#include "ie/dequant.hpp"
#include "ie/ops.hpp"
#include "ie/quant_blocks.hpp"   // block_q8_1x (batched-verify scratch sizing)
#include "ie/dequant_ref.hpp"    // ie::ref host dequant (universal fallback types)

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace ie {

// Forward decl — defined in src/ops/elementwise.cpp (same forward-decl
// pattern as qwen36.cpp:158-165; hoisted here for the dense forward).
sycl::event residual_add_rms_norm_fused(sycl::queue& q,
                                        sycl::half* ws_x,
                                        const sycl::half* ws_block,
                                        const float* w_norm,
                                        sycl::half* ws_normed,
                                        uint32_t n_rows, uint32_t hidden,
                                        float eps,
                                        const std::vector<sycl::event>& deps = {});
// P4 B70: residual_add + rms_norm_f32w in one launch, bit for bit (src/ops/elementwise.cpp)
sycl::event residual_add_rms_norm_exact(sycl::queue& q, sycl::half* ws_x, const sycl::half* ws_block, const float* w_norm,
                                        sycl::half* ws_normed, uint32_t n_rows, uint32_t hidden, float eps,
                                        const std::vector<sycl::event>& deps = {});
// P4 B70: the three norms above + quantize_q8_1 of the normed rows into out_q8 (block_q8_1x [n_rows * hidden / 32]), one
// launch, the same bits as the norm then quantize_q8_1 (hidden % 32 == 0, 512 < hidden <= 8192)
sycl::event rms_norm_f32w_quant_q8_1(sycl::queue& q, const sycl::half* x, const float* w, sycl::half* y, void* out_q8,
                                     uint32_t n_rows, uint32_t hidden, float eps, const std::vector<sycl::event>& deps = {});
sycl::event residual_add_rms_norm_exact_quant_q8_1(sycl::queue& q, sycl::half* ws_x, const sycl::half* ws_block, const float* w_norm,
                                                   sycl::half* ws_normed, void* out_q8, uint32_t n_rows, uint32_t hidden, float eps,
                                                   const std::vector<sycl::event>& deps = {});
sycl::event residual_add_rms_norm_fused_quant_q8_1(sycl::queue& q, sycl::half* ws_x, const sycl::half* ws_block, const float* w_norm,
                                                   sycl::half* ws_normed, void* out_q8, uint32_t n_rows, uint32_t hidden, float eps,
                                                   const std::vector<sycl::event>& deps = {});

namespace dense {

// Granite-3.x value-gated scalar multiply (in-place): x[i] *= c, in fp32 then
// stored back fp16.  Dense-path-only helper — the crown applies no such global
// scale.  Every call site is guarded by a `!= default-multiplier` check, so for
// all non-Granite models this kernel is never launched (byte-identical path).
inline sycl::event scale_inplace(sycl::queue& q, sycl::half* x, float c,
                                 uint64_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        x[i] = sycl::half(float(x[i]) * c);
    });
}

// Helper: load a tensor from GGUF onto device, return device pointer.
// `expected` may be DType::kCount to skip the dtype check (any).
// [copied: qwen36.cpp:172-188]
template <typename T>
T* upload(DeviceAllocator& alloc, const GgufTensorInfo* t,
          std::vector<void*>& owned, std::string& err,
          DType expected = DType::kCount) {
    if (!t) { err = "tensor not found"; return nullptr; }
    // Coerce BF16/F16 → F32 when an F32 tensor is expected. Community/Dreamified/
    // dynamic GGUFs often store the tiny norm/gate/router tensors in BF16 or F16;
    // converting here (host — these tensors are small) fixes the whole class of
    // "dtype mismatch: BF16 expected F32" load failures across every arch.
    if (expected == DType::kF32 &&
        (t->dtype == DType::kBF16 || t->dtype == DType::kF16)) {
        const uint64_t n = t->nbytes / sizeof(uint16_t);
        std::vector<float> f32(n);
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        if (t->dtype == DType::kBF16)
            for (uint64_t i = 0; i < n; ++i) {
                uint32_t b = uint32_t(src[i]) << 16; std::memcpy(&f32[i], &b, sizeof(float));
            }
        else
            for (uint64_t i = 0; i < n; ++i) f32[i] = fp16_to_fp32(src[i]);
        void* d = alloc.malloc(n * sizeof(float));
        if (!d) { err = "malloc failed"; return nullptr; }
        alloc.h2d(d, f32.data(), n * sizeof(float));
        owned.push_back(d);
        return static_cast<T*>(d);
    }
    if (expected != DType::kCount && t->dtype != expected) {
        err = std::string("tensor dtype mismatch: ") +
              std::string(type_name(t->dtype)) + " expected " +
              std::string(type_name(expected));
        return nullptr;
    }
    void* d = alloc.malloc(t->nbytes);
    if (!d) { err = "malloc failed"; return nullptr; }
    alloc.h2d(d, t->data, t->nbytes);
    owned.push_back(d);
    return static_cast<T*>(d);
}

// IE_Q4K_SOA_V2 (DEFAULT ON): route the mainstream Q4_K decode GEMV (gemv_q_i8,
// attn q/k/v/o + ffn gate/up + ffn_down) through gemv_q4_K_soa_q8_v2 — the
// coalesced-load SoA int-dot kernel — instead of the AoS gemv_q4_K_q8. The loader
// repacks Q4_K weights to the SoA streams at upload (maybe_upload_q4k_soa_v2).
// Numerics == gemv_q4_K_q8 modulo cross-lane fp-reassociation (validated PPL-neutral
// on qwen3 + qwen2; +~13% dense decode). OPT-OUT with IE_Q4K_SOA_V2=0 (falls back to
// the byte-identical legacy AoS path). MoE/crown decode is unaffected (own kernels).
inline bool q4k_soa_v2_enabled() {
    // Default ON; only an explicit IE_Q4K_SOA_V2=0 disables it (unset / any other
    // value = ON).
    static const bool on = []{
        const char* e = std::getenv("IE_Q4K_SOA_V2");
        return !e || e[0] != '0';
    }();
    return on;
}

// When IE_Q4K_SOA_V2 is set, repack an already-uploaded AoS Q4_K weight into the
// five natural-order SoA streams (repack_q4_K_to_soa — bit-identical layout move,
// ie-q4soa-test) and stash the device pointers in `out.soa_q4_*` for
// gemv_q4_K_soa_q8_v2. ADDITIVE: `out.p` (AoS) is untouched (prefill / ffn_down /
// lm_head still use it). Best-effort — any skip (gate off, bad geometry, OOM)
// leaves soa_q4_q null so gemv_q_i8 transparently falls back to gemv_q4_K_q8.
inline void maybe_upload_q4k_soa_v2(DeviceAllocator& alloc,
                                    const GgufTensorInfo* t,
                                    DenseQuantPtr& out,
                                    std::vector<void*>& owned) {
    if (!q4k_soa_v2_enabled() || !t || t->dtype != DType::kQ4_K || t->n_dims != 2)
        return;
    const uint32_t K = uint32_t(t->shape[0]);   // ggml: shape[0] = contiguous (K)
    const uint32_t N = uint32_t(t->shape[1]);
    if (K == 0 || N == 0 || (K % kQK_K) != 0) return;   // AoS stays valid
    const uint64_t q_n  = uint64_t(N) * (K / 2);
    const uint64_t sc_n = uint64_t(N) * (K / 32);
    const uint64_t d_n  = uint64_t(N) * (K / 256);
    std::vector<uint8_t>  h_q(q_n, 0);
    std::vector<int8_t>   h_sc(sc_n, 0), h_mn(sc_n, 0);
    std::vector<uint16_t> h_d(d_n, 0), h_dm(d_n, 0);
    repack_q4_K_to_soa(t->data, K, N, h_q.data(), h_sc.data(), h_mn.data(),
                       h_d.data(), h_dm.data());
    auto* d_q  = static_cast<uint8_t*>(alloc.malloc(q_n));
    auto* d_sc = static_cast<int8_t*>(alloc.malloc(sc_n));
    auto* d_mn = static_cast<int8_t*>(alloc.malloc(sc_n));
    auto* d_d  = static_cast<uint16_t*>(alloc.malloc(d_n * sizeof(uint16_t)));
    auto* d_dm = static_cast<uint16_t*>(alloc.malloc(d_n * sizeof(uint16_t)));
    if (!d_q || !d_sc || !d_mn || !d_d || !d_dm) return;   // OOM → AoS fallback
    owned.push_back(d_q);  owned.push_back(d_sc); owned.push_back(d_mn);
    owned.push_back(d_d);  owned.push_back(d_dm);
    alloc.h2d(d_q,  h_q.data(),  q_n);
    alloc.h2d(d_sc, h_sc.data(), sc_n);
    alloc.h2d(d_mn, h_mn.data(), sc_n);
    alloc.h2d(d_d,  h_d.data(),  d_n * sizeof(uint16_t));
    alloc.h2d(d_dm, h_dm.data(), d_n * sizeof(uint16_t));
    out.soa_q4_q = d_q; out.soa_q4_sc = d_sc; out.soa_q4_mn = d_mn;
    out.soa_q4_d = d_d; out.soa_q4_dmin = d_dm;
}

// IE_Q6K_SOA_V2 (DEFAULT ON): route the universal Q6_K lm_head decode GEMV
// through gemv_q6_soa_q8_v2 — the coalesced-load SoA int-dot kernel — instead of
// the AoS gemv_q6_K_q8. Every dense GGUF's lm_head (output / tied token_embd) is
// Q6_K, so a coalesced Q6 lm_head helps EVERY model's decode. Numerics ==
// gemv_q6_K_q8 modulo cross-lane fp-reassociation (both W6A8 int-dot; pure layout
// move). OPT-OUT with IE_Q6K_SOA_V2=0 (falls back to the AoS int-dot path).
inline bool q6k_soa_v2_enabled() {
    static const bool on = []{
        const char* e = std::getenv("IE_Q6K_SOA_V2");
        return !e || e[0] != '0';   // unset / any non-'0' = ON; opt out with =0
    }();
    return on;
}

// Repack an AoS Q6_K weight into the four natural-order SoA-Q6 streams
// (repack_q6_K_to_soa — bit-identical layout move) and stash the device pointers
// in `out.soa_q6_*` for gemv_q6_soa_q8_v2. ADDITIVE: `out.p` (AoS) is untouched.
// Best-effort — any skip (gate off, non-Q6_K, bad geometry, OOM) leaves
// soa_q6_lo null so the lm_head decode transparently falls back to gemv_q6_K_q8.
// NOTE: h_lo/h_hi MUST be zero-init (the bit-plane repack is read-modify-write).
inline void maybe_upload_q6k_soa_v2(DeviceAllocator& alloc,
                                    const GgufTensorInfo* t,
                                    DenseQuantPtr& out,
                                    std::vector<void*>& owned) {
    if (!q6k_soa_v2_enabled() || !t || t->dtype != DType::kQ6_K || t->n_dims != 2)
        return;
    const uint32_t K = uint32_t(t->shape[0]);   // ggml: shape[0] = contiguous (K)
    const uint32_t N = uint32_t(t->shape[1]);
    if (K == 0 || N == 0 || (K % kQK_K) != 0) return;   // AoS stays valid
    const uint64_t lo_n = uint64_t(N) * (K / 2);
    const uint64_t hi_n = uint64_t(N) * (K / 4);
    const uint64_t sc_n = uint64_t(N) * (K / 16);
    const uint64_t d_n  = uint64_t(N) * (K / 256);
    std::vector<uint8_t>  h_lo(lo_n, 0), h_hi(hi_n, 0);
    std::vector<int8_t>   h_sc(sc_n, 0);
    std::vector<uint16_t> h_d(d_n, 0);
    repack_q6_K_to_soa(t->data, K, N, h_lo.data(), h_hi.data(), h_sc.data(), h_d.data());
    auto* d_lo = static_cast<uint8_t*>(alloc.malloc(lo_n));
    auto* d_hi = static_cast<uint8_t*>(alloc.malloc(hi_n));
    auto* d_sc = static_cast<int8_t*>(alloc.malloc(sc_n));
    auto* d_d  = static_cast<uint16_t*>(alloc.malloc(d_n * sizeof(uint16_t)));
    if (!d_lo || !d_hi || !d_sc || !d_d) return;   // OOM → AoS fallback
    owned.push_back(d_lo); owned.push_back(d_hi);
    owned.push_back(d_sc); owned.push_back(d_d);
    alloc.h2d(d_lo, h_lo.data(), lo_n);
    alloc.h2d(d_hi, h_hi.data(), hi_n);
    alloc.h2d(d_sc, h_sc.data(), sc_n);
    alloc.h2d(d_d,  h_d.data(),  d_n * sizeof(uint16_t));
    out.soa_q6_lo = d_lo; out.soa_q6_hi = d_hi;
    out.soa_q6_sc = d_sc; out.soa_q6_d  = d_d;
}

// 2026-10-28 (Nanbeige4.3-33B, docs/research/2026-10-28-nanbeige43-port-plan.md P3-A): the per-layer Q6_K projections
// as the 27B split's c32 streams (P4 B21, gemv_kq_c32.cpp) instead of AoS blocks. The AoS decode was W6A16 gemv_q6_K
// for K = 7168 and, for ffn_down (K = 22016: the SLM slab does not fit), scalar gemm_q6_K at M = 1 -- the 140 GB/s
// cliff; the one-card baseline streamed 152 GB/s effective. The c32 kernel reads the K-quant at its own 6.56 bpw with
// the Q8_0-SoA lane map (coalesced wide loads) and takes any T (rows 2..16 in one pass, 16s beyond). Same bytes as
// AoS, so VRAM is unchanged; the GGUF's own quants and scales (a layout move). W6A8 like the Q4_K decode (W4A8).
// Default ON for the per-layer weights only (the lm_head keeps its SoA-Q6 v2); IE_DENSE_KQ_C32=0 = the AoS path (A/B).
inline bool q6k_c32_enabled() {
    static const bool off = [] { const char* e = std::getenv("IE_DENSE_KQ_C32"); return e && *e == '0'; }();
    return !off;
}
// Repack host Q6_K blocks [N rows x K] into the four c32 streams on `alloc`'s device and point `out` at them.
// Returns false (out untouched) when the gate is off, the geometry does not fit the kernel (K % 256), or on OOM.
inline bool upload_q6k_c32(DeviceAllocator& alloc, const void* blocks, uint32_t K, uint32_t N,
                           DenseQuantPtr& out, std::vector<void*>& owned) {
    if (!q6k_c32_enabled() || !blocks || K == 0 || N == 0 || (K % kQK_K) != 0) return false;
    const uint64_t lo_n = uint64_t(N) * (K / 2), hi_n = uint64_t(N) * (K / 4);
    const uint64_t sc_n = uint64_t(N) * (K / 16), d_n = uint64_t(N) * (K / 256);
    std::vector<uint8_t> h_lo(lo_n), h_hi(hi_n);
    std::vector<int8_t> h_sc(sc_n);
    std::vector<uint16_t> h_d(d_n);
    repack_q6_K_to_c32(blocks, K, N, h_lo.data(), h_hi.data(), h_sc.data(), h_d.data());
    auto* d_lo = static_cast<uint8_t*>(alloc.malloc(lo_n));
    auto* d_hi = static_cast<uint8_t*>(alloc.malloc(hi_n));
    auto* d_sc = static_cast<int8_t*>(alloc.malloc(sc_n));
    auto* d_d  = static_cast<uint16_t*>(alloc.malloc(d_n * sizeof(uint16_t)));
    if (!d_lo || !d_hi || !d_sc || !d_d) {
        for (void* p : {static_cast<void*>(d_lo), static_cast<void*>(d_hi), static_cast<void*>(d_sc), static_cast<void*>(d_d)})
            if (p) alloc.free(p);
        return false;   // the caller uploads the AoS blocks as before
    }
    owned.push_back(d_lo); owned.push_back(d_hi); owned.push_back(d_sc); owned.push_back(d_d);
    alloc.h2d(d_lo, h_lo.data(), lo_n);
    alloc.h2d(d_hi, h_hi.data(), hi_n);
    alloc.h2d(d_sc, h_sc.data(), sc_n);
    alloc.h2d(d_d,  h_d.data(),  d_n * sizeof(uint16_t));
    out.kq_lo = d_lo; out.kq_hi = d_hi; out.kq_sc = d_sc; out.kq_d = d_d;
    out.p = nullptr; out.dt = DType::kQ6_K;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[dense] Q6_K projections on the c32 int-dot kernel (IE_DENSE_KQ_C32=0 keeps the AoS path)\n"); }
    return true;
}

// The same for the per-layer Q4_K projections (upload_q6k_c32's note): lo + u16 scale|min per 32 + u32 d|dmin per 256, no hi
// plane (kq_hi stays null, dt = kQ4_K). These streams REPLACE the AoS blocks and the SoA v2 copy (maybe_upload_q4k_soa_v2 keeps
// both), so a Q4_K weight is on the card once. OPT-IN with IE_DENSE_Q4K_C32=1; the lm_head and embeddings are not affected.
inline bool q4k_c32_enabled() {
    static const bool on = [] { const char* e = std::getenv("IE_DENSE_Q4K_C32"); return e && *e == '1'; }();
    return on;
}
inline bool upload_q4k_c32(DeviceAllocator& alloc, const void* blocks, uint32_t K, uint32_t N,
                           DenseQuantPtr& out, std::vector<void*>& owned) {
    if (!q4k_c32_enabled() || !blocks || K == 0 || N == 0 || (K % kQK_K) != 0) return false;
    const uint64_t lo_n = uint64_t(N) * (K / 2), sm_n = uint64_t(N) * (K / 32), dm_n = uint64_t(N) * (K / 256);
    std::vector<uint8_t> h_lo(lo_n);
    std::vector<uint16_t> h_sm(sm_n);
    std::vector<uint32_t> h_dm(dm_n);
    repack_q4_K_to_c32(blocks, K, N, h_lo.data(), h_sm.data(), h_dm.data());
    void* d_lo = alloc.malloc(lo_n);
    void* d_sm = alloc.malloc(sm_n * sizeof(uint16_t));
    void* d_dm = alloc.malloc(dm_n * sizeof(uint32_t));
    if (!d_lo || !d_sm || !d_dm) {
        for (void* p : {d_lo, d_sm, d_dm}) if (p) alloc.free(p);
        return false;   // the caller uploads the AoS blocks as before
    }
    owned.push_back(d_lo); owned.push_back(d_sm); owned.push_back(d_dm);
    alloc.h2d(d_lo, h_lo.data(), lo_n);
    alloc.h2d(d_sm, h_sm.data(), sm_n * sizeof(uint16_t));
    alloc.h2d(d_dm, h_dm.data(), dm_n * sizeof(uint32_t));
    out.kq_lo = d_lo; out.kq_hi = nullptr; out.kq_sc = d_sm; out.kq_d = d_dm;
    out.p = nullptr; out.dt = DType::kQ4_K;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[dense] Q4_K projections on the c32 int-dot kernel (IE_DENSE_Q4K_C32=1)\n"); }
    return true;
}
// A weight in the c32 streams (W.kq_lo set): T quantized rows through its int-dot kernel, and its fp16 expansion for the prefill
// GEMM. The type picks the kernel; every c32 branch below goes through these two.
inline sycl::event c32_gemv(sycl::queue& q, const void* x_q8, const DenseQuantPtr& W, sycl::half* y, uint32_t K, uint32_t N,
                            uint32_t T, const std::vector<sycl::event>& deps = {}) {
    if (W.dt == DType::kQ4_K)
        return gemv_q4k_c32_q8(q, x_q8, static_cast<const uint8_t*>(W.kq_lo), static_cast<const uint16_t*>(W.kq_sc),
                               static_cast<const uint32_t*>(W.kq_d), y, K, N, T, deps);
    return gemv_q6k_c32_q8(q, x_q8, static_cast<const uint8_t*>(W.kq_lo), static_cast<const uint8_t*>(W.kq_hi),
                           static_cast<const int8_t*>(W.kq_sc), static_cast<const uint16_t*>(W.kq_d), y, K, N, T, deps);
}
inline sycl::event c32_to_Bt(sycl::queue& q, const DenseQuantPtr& W, sycl::half* Bt, uint32_t K, uint32_t N,
                             const std::vector<sycl::event>& deps = {}) {
    if (W.dt == DType::kQ4_K)
        return dequant_q4k_c32_to_Bt(q, static_cast<const uint8_t*>(W.kq_lo), static_cast<const uint16_t*>(W.kq_sc),
                                     static_cast<const uint32_t*>(W.kq_d), Bt, K, N, deps);
    return dequant_q6k_c32_to_Bt(q, static_cast<const uint8_t*>(W.kq_lo), static_cast<const uint8_t*>(W.kq_hi),
                                 static_cast<const int8_t*>(W.kq_sc), static_cast<const uint16_t*>(W.kq_d), Bt, K, N, deps);
}

// Weight loader for the dense path.  [copied: qwen36.cpp:191-208, with the
// hard-fail dtype policy + F16 transpose-upload changes documented above]
// `c32`: a per-layer Q6_K projection may take the c32 streams (upload_q6k_c32; Q4_K: upload_q4k_c32, opt-in); the lm_head and embeddings pass false.
inline DenseQuantPtr upload_quant_dense(DeviceAllocator& alloc,
                                        const GgufTensorInfo* t,
                                        std::vector<void*>& owned,
                                        std::string& err,
                                        bool c32 = false) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    if (t->dtype == DType::kF16) {
        // Host transpose [N, K] → [K, N] into a staging buffer, upload the
        // transposed copy only.  ~8 MB per qwen3-8b attn_v tensor.
        const uint64_t K = t->shape[0];   // ggml: shape[0] = contiguous dim
        const uint64_t N = t->shape[1];
        if (t->n_dims != 2 || K == 0 || N == 0 ||
            t->nbytes != K * N * sizeof(uint16_t)) {
            err = std::string("f16 tensor '") + std::string(t->name) +
                  "': unexpected geometry";
            return out;
        }
        std::vector<uint16_t> staging(K * N);
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        for (uint64_t n = 0; n < N; ++n)
            for (uint64_t k = 0; k < K; ++k)
                staging[k * N + n] = src[n * K + k];
        void* d = alloc.malloc(t->nbytes);
        if (!d) { err = "malloc failed"; return out; }
        alloc.h2d(d, staging.data(), t->nbytes);
        owned.push_back(d);
        out.p = d;
        out.dt = DType::kF16;
        return out;
    }
    if (t->dtype == DType::kBF16) {
        // BF16 → F16 on the host (BF16 is the top 16 bits of an fp32), then the
        // same [N,K] → [K,N] transpose-upload as the F16 path. Weights are small,
        // so BF16's wider exponent doesn't overflow F16. Unsloth "dynamic"/XL
        // quants keep a few sensitive layers (e.g. late attn/shexp) at BF16.
        const uint64_t K = t->shape[0], N = t->shape[1];
        if (t->n_dims != 2 || K == 0 || N == 0 ||
            t->nbytes != K * N * sizeof(uint16_t)) {
            err = std::string("bf16 tensor '") + std::string(t->name) +
                  "': unexpected geometry";
            return out;
        }
        std::vector<uint16_t> staging(K * N);
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        for (uint64_t n = 0; n < N; ++n)
            for (uint64_t k = 0; k < K; ++k) {
                uint32_t bits = uint32_t(src[n * K + k]) << 16;
                float f; std::memcpy(&f, &bits, sizeof(f));
                staging[k * N + n] = fp32_to_fp16(f);
            }
        void* d = alloc.malloc(K * N * sizeof(uint16_t));
        if (!d) { err = "malloc failed"; return out; }
        alloc.h2d(d, staging.data(), K * N * sizeof(uint16_t));
        owned.push_back(d);
        out.p = d;
        out.dt = DType::kF16;
        return out;
    }
    if (t->dtype != DType::kQ4_K && t->dtype != DType::kQ6_K) {
        err = std::string("tensor '") + std::string(t->name) +
              "' dtype unsupported by dense path: " +
              std::string(type_name(t->dtype)) +
              " (supported: Q4_K, Q6_K, F16, BF16) — refusing to load";
        return out;
    }
    if (c32 && t->dtype == DType::kQ6_K && t->n_dims == 2 &&
        upload_q6k_c32(alloc, t->data, uint32_t(t->shape[0]), uint32_t(t->shape[1]), out, owned))
        return out;   // the c32 streams instead of the AoS blocks (same bytes)
    if (c32 && t->dtype == DType::kQ4_K && t->n_dims == 2 &&
        upload_q4k_c32(alloc, t->data, uint32_t(t->shape[0]), uint32_t(t->shape[1]), out, owned))
        return out;   // (opt-in) instead of the AoS blocks and the SoA v2 copy
    void* d = alloc.malloc(t->nbytes);
    if (!d) { err = "malloc failed"; return out; }
    alloc.h2d(d, t->data, t->nbytes);
    owned.push_back(d);
    out.p = d;
    out.dt = t->dtype;
    maybe_upload_q4k_soa_v2(alloc, t, out, owned);   // IE_Q4K_SOA_V2 opt-in (no-op otherwise)
    return out;
}

// EXL3 weight loader: uploads the packed trellis (kEXL3) verbatim + its two F16
// side-vectors suh[K]/svh[N]. The kernel (gemv_exl3_forward) decodes natively at
// inference — nothing is dequantized here. bits = trellis.shape[0]/16 (the trellis
// is [16*bits, N/16, K/16]; see DType::kEXL3). EXL3 weights are HF-natural NEOX
// order, so q/k are NEVER row-un-permuted (the caller skips the llama permute).
inline DenseQuantPtr upload_exl3(DeviceAllocator& alloc,
                                 const GgufTensorInfo* trellis,
                                 const GgufTensorInfo* suh,
                                 const GgufTensorInfo* svh,
                                 std::vector<void*>& owned, std::string& err) {
    DenseQuantPtr out;
    if (!trellis || !suh || !svh) { err = "exl3: missing trellis/suh/svh sibling"; return out; }
    if (trellis->dtype != DType::kEXL3) { err = "exl3: trellis dtype not kEXL3"; return out; }
    auto up = [&](const GgufTensorInfo* ti) -> void* {
        void* d = alloc.malloc(ti->nbytes);
        if (!d) { err = "exl3: malloc failed"; return nullptr; }
        alloc.h2d(d, ti->data, ti->nbytes);
        owned.push_back(d);
        return d;
    };
    void* dt = up(trellis); if (!err.empty()) return out;
    void* ds = up(suh);     if (!err.empty()) return out;
    void* dv = up(svh);     if (!err.empty()) return out;
    out.p = dt; out.dt = DType::kEXL3; out.suh = ds; out.svh = dv;
    out.bits = uint32_t(trellis->shape[0] / 16);
    return out;
}

// Q5_K/Q8_0 → device F16 [K,N] (transposed dequant), consumable by the F16
// branch of gemv_q / gemv_q_T. Copied from qwen3moe.cpp:30-53 (copy-not-hoist;
// the qwen3moe/qwen35 copies stay — P2/P3 iron rule). SIBLING of
// upload_quant_dense: that function's Q4_K/Q6_K/F16 hard-fail policy is
// UNCHANGED; only loaders that opt in call the _auto path below.
inline DenseQuantPtr upload_dequant_to_fp16(DeviceAllocator& alloc,
                                            const GgufTensorInfo* t,
                                            std::vector<void*>& owned,
                                            std::string& err) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    if (t->n_dims != 2) { err = "dequant_to_fp16: expected 2-D weight"; return out; }
    const uint32_t K = uint32_t(t->shape[0]), N = uint32_t(t->shape[1]);
    if (K == 0 || N == 0) { err = "dequant_to_fp16: zero dim"; return out; }
    void* packed = alloc.malloc(t->nbytes);
    if (!packed) { err = "malloc failed (packed)"; return out; }
    alloc.h2d(packed, t->data, t->nbytes);
    auto* d = static_cast<sycl::half*>(alloc.malloc(uint64_t(K) * N * sizeof(sycl::half)));
    if (!d) { alloc.free(packed); err = "malloc failed (fp16)"; return out; }
    sycl::event e;
    if      (t->dtype == DType::kQ5_K) e = dequant_q5_K_to_Bt(alloc.queue(), packed, d, K, N);
    else if (t->dtype == DType::kQ8_0) e = dequant_q8_0_to_Bt(alloc.queue(), packed, d, K, N);
    else { alloc.free(packed); alloc.free(d);
           err = std::string("dequant_to_fp16: unsupported ") + std::string(type_name(t->dtype));
           return out; }
    e.wait();
    alloc.free(packed);
    owned.push_back(d);
    out.p = d; out.dt = DType::kF16;
    return out;
}
// True iff `dt` rides the host universal dequant→fp16 fallback (a valid GGUF
// weight quant with no native/device fast path yet — see upload_host_dequant_to_fp16).
inline bool is_host_fallback_dtype(DType dt) noexcept {
    return dt == DType::kQ4_0 || dt == DType::kQ4_1 ||
           dt == DType::kQ5_0 || dt == DType::kQ5_1 ||
           dt == DType::kQ2_K || dt == DType::kQ3_K ||
           dt == DType::kIQ4_NL || dt == DType::kIQ4_XS ||
           dt == DType::kIQ3_XXS;
}

// Universal load fallback: host-dequant a 2-D weight of a quant type that has NO
// device _to_Bt kernel (Q4_1/Q5_0/Q5_1/Q2_K/Q3_K) to device F16 [K,N], the same
// transposed layout the device dequant path produces, so the downstream fp16
// GEMV/GEMM consumes it identically. Correctness-first (llama.cpp's guarantee: a
// missing fast kernel makes a quant SLOWER, never unloadable). ie::ref is the
// bit-exact-vs-ggml host reference (tests/unit/dequant_ref_test). Slower than a
// device kernel (host scalar loop, once at load) — a perf follow-up may add
// dequant_*_to_Bt kernels, but this is never a load gate.
inline DenseQuantPtr upload_host_dequant_to_fp16(DeviceAllocator& alloc,
                                                 const GgufTensorInfo* t,
                                                 std::vector<void*>& owned,
                                                 std::string& err) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    if (t->n_dims != 2) { err = "host_dequant: expected 2-D weight"; return out; }
    const uint64_t K = t->shape[0], N = t->shape[1];
    if (K == 0 || N == 0) { err = "host_dequant: zero dim"; return out; }
    const uint64_t n = K * N;
    // ggml-natural order: f32[nn*K + k] (nn output rows of K contiguous elems).
    std::vector<float> f32(n);
    switch (t->dtype) {
        case DType::kQ4_0: ie::ref::dequant_q4_0_buffer(t->data, n, f32.data()); break;
        case DType::kQ4_1: ie::ref::dequant_q4_1_buffer(t->data, n, f32.data()); break;
        case DType::kQ5_0: ie::ref::dequant_q5_0_buffer(t->data, n, f32.data()); break;
        case DType::kQ5_1: ie::ref::dequant_q5_1_buffer(t->data, n, f32.data()); break;
        case DType::kQ2_K: ie::ref::dequant_q2_K_buffer(t->data, n, f32.data()); break;
        case DType::kQ3_K: ie::ref::dequant_q3_K_buffer(t->data, n, f32.data()); break;
        case DType::kIQ4_NL: ie::ref::dequant_iq4_nl_buffer(t->data, n, f32.data()); break;
        case DType::kIQ4_XS: ie::ref::dequant_iq4_xs_buffer(t->data, n, f32.data()); break;
        case DType::kIQ3_XXS: ie::ref::dequant_iq3_xxs_buffer(t->data, n, f32.data()); break;
        default:
            err = std::string("host_dequant: unsupported ") + std::string(type_name(t->dtype));
            return out;
    }
    // Transpose [N,K] → [K,N] fp16 (staging[k*N + nn]) — identical to the F16 and
    // device-dequant upload layouts.
    std::vector<uint16_t> staging(n);
    for (uint64_t nn = 0; nn < N; ++nn)
        for (uint64_t k = 0; k < K; ++k)
            staging[k * N + nn] = fp32_to_fp16(f32[nn * K + k]);
    void* d = alloc.malloc(n * sizeof(uint16_t));
    if (!d) { err = "malloc failed (host_dequant fp16)"; return out; }
    alloc.h2d(d, staging.data(), n * sizeof(uint16_t));
    owned.push_back(d);
    out.p = d;
    out.dt = DType::kF16;
    return out;
}

// Auto upload: Q5_K/Q8_0 → device fp16 dequant; Q4_1/Q5_0/Q5_1/Q2_K/Q3_K → host
// fp16 dequant fallback; Q4_K/Q6_K/F16/BF16 ride upload_quant_dense. Sibling of
// upload_quant_dense (NOT a widening of it) — opt-in only, so the crown/validated
// dense loads that keep calling upload_quant_dense are byte-identical.
inline DenseQuantPtr upload_quant_dense_auto(DeviceAllocator& alloc,
                                             const GgufTensorInfo* t,
                                             std::vector<void*>& owned,
                                             std::string& err,
                                             bool c32 = false) {
    if (!t) { err = "tensor not found"; return {}; }
    if (t->dtype == DType::kQ5_K || t->dtype == DType::kQ8_0)
        return upload_dequant_to_fp16(alloc, t, owned, err);
    if (is_host_fallback_dtype(t->dtype))
        return upload_host_dequant_to_fp16(alloc, t, owned, err);
    return upload_quant_dense(alloc, t, owned, err, c32);
}

// Universal token-embedding fallback. Dequant an embedding TABLE of any quant
// type that lacks a native embedding_lookup kernel → F16 in ggml-NATURAL order
// ([vocab][hidden], hidden contiguous — NO transpose), so embedding_lookup_f16
// consumes it directly. token_embd ships [hidden,vocab] in the GGUF header but is
// vocab-row-major (hidden contiguous), so a flat natural dequant already yields
// the [vocab][hidden] F16 table (same as the crown APEX BF16 path, c965936).
// Correctness-first: a missing fast kernel makes a quant load SLOWER (host scalar
// loop, once) but NEVER unloadable — llama.cpp's universality guarantee. Returns
// a raw F16 device pointer (caller sets token_embd_dtype_ = kF16).
inline void* upload_embd_any_to_f16(DeviceAllocator& alloc,
                                    const GgufTensorInfo* t,
                                    std::vector<void*>& owned,
                                    std::string& err) {
    if (!t) { err = "tensor not found"; return nullptr; }
    if (t->n_dims != 2) { err = "embd_dequant: expected 2-D token_embd"; return nullptr; }
    const uint64_t n = uint64_t(t->shape[0]) * uint64_t(t->shape[1]);
    if (n == 0) { err = "embd_dequant: zero dim"; return nullptr; }
    std::vector<uint16_t> f16(n);
    if (t->dtype == DType::kF16) {
        std::memcpy(f16.data(), t->data, n * sizeof(uint16_t));
    } else if (t->dtype == DType::kBF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t bits = uint32_t(src[i]) << 16; float f; std::memcpy(&f, &bits, sizeof(f));
            f16[i] = fp32_to_fp16(f);
        }
    } else if (t->dtype == DType::kF32) {
        const auto* src = reinterpret_cast<const float*>(t->data);
        for (uint64_t i = 0; i < n; ++i) f16[i] = fp32_to_fp16(src[i]);
    } else {
        std::vector<float> f32(n);
        switch (t->dtype) {
            case DType::kQ4_0: ie::ref::dequant_q4_0_buffer(t->data, n, f32.data()); break;
            case DType::kQ4_1: ie::ref::dequant_q4_1_buffer(t->data, n, f32.data()); break;
            case DType::kQ5_0: ie::ref::dequant_q5_0_buffer(t->data, n, f32.data()); break;
            case DType::kQ5_1: ie::ref::dequant_q5_1_buffer(t->data, n, f32.data()); break;
            case DType::kQ8_0: ie::ref::dequant_q8_0_buffer(t->data, n, f32.data()); break;
            case DType::kQ2_K: ie::ref::dequant_q2_K_buffer(t->data, n, f32.data()); break;
            case DType::kQ3_K: ie::ref::dequant_q3_K_buffer(t->data, n, f32.data()); break;
            case DType::kQ4_K: ie::ref::dequant_q4_K_buffer(t->data, n, f32.data()); break;
            case DType::kQ5_K: ie::ref::dequant_q5_K_buffer(t->data, n, f32.data()); break;
            case DType::kQ6_K: ie::ref::dequant_q6_K_buffer(t->data, n, f32.data()); break;
            case DType::kIQ4_NL: ie::ref::dequant_iq4_nl_buffer(t->data, n, f32.data()); break;
            case DType::kIQ4_XS: ie::ref::dequant_iq4_xs_buffer(t->data, n, f32.data()); break;
            case DType::kIQ3_XXS: ie::ref::dequant_iq3_xxs_buffer(t->data, n, f32.data()); break;
            default:
                err = std::string("token_embd: no dequant for ") + std::string(type_name(t->dtype));
                return nullptr;
        }
        for (uint64_t i = 0; i < n; ++i) f16[i] = fp32_to_fp16(f32[i]);
    }
    void* d = alloc.malloc(n * sizeof(uint16_t));
    if (!d) { err = "malloc failed (embd f16)"; return nullptr; }
    alloc.h2d(d, f16.data(), n * sizeof(uint16_t));
    owned.push_back(d);
    return d;
}

// Phi-unblock Task 2: slice output-rows [n0, n0+n_slice) out of a packed [K,N]
// GGUF tensor and upload via the auto path (Q5_K/Q8_0 dequant-to-fp16;
// Q4_K/Q6_K/F16 ride upload_quant_dense). row_bytes = nbytes / N — each output
// row is a contiguous superblock span (same invariant as
// upload_quant_dense_permuted), so a row-range slice is a pure byte copy, NO
// requant. The synthetic GgufTensorInfo describes the slice [K, n_slice].
// Used for the fused attn_qkv V-slice and the fused ffn_up gate/up slices (no
// permute); the permuted variant below handles the Q/K slices.
inline DenseQuantPtr upload_quant_dense_row_slice(
        DeviceAllocator& alloc, const GgufTensorInfo* t,
        uint64_t n0, uint64_t n_slice,
        std::vector<void*>& owned, std::string& err) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    const uint64_t K = t->shape[0], N = t->shape[1];
    if (t->n_dims != 2 || K == 0 || N == 0 || n0 + n_slice > N) {
        err = std::string("row_slice '") + std::string(t->name) + "': bad geometry";
        return out;
    }
    // F16 is [N,K] row-major in the GGUF (per upload_quant_dense's transpose
    // comment) → a fused F16 weight cannot be sliced by a flat byte offset the
    // same way. No phi3 fused tensor is F16 (attn_qkv=Q5_K, ffn_up=Q4_K), so
    // refuse rather than slice incorrectly.
    if (t->dtype == DType::kF16) {
        err = std::string("row_slice '") + std::string(t->name) +
              "': F16 fused slice unsupported";
        return out;
    }
    const uint64_t row_bytes = t->nbytes / N;
    if (row_bytes * N != t->nbytes) {
        err = std::string("row_slice '") + std::string(t->name) + "': nbytes % N != 0";
        return out;
    }
    // Slice-view: same dtype/K, the contiguous run of n_slice output rows.
    GgufTensorInfo s = *t;
    s.data     = t->data + n0 * row_bytes;
    s.nbytes   = n_slice * row_bytes;
    s.shape[1] = n_slice;
    return upload_quant_dense_auto(alloc, &s, owned, err);
}

// Forward decl — defined just below; the permuted slicer delegates Q4_K/Q6_K
// slices to it.
inline DenseQuantPtr upload_quant_dense_permuted(DeviceAllocator& alloc,
                                                 const GgufTensorInfo* t,
                                                 std::vector<void*>& owned,
                                                 std::string& err,
                                                 const std::vector<uint32_t>& perm,
                                                 bool c32 = false);

// Phi-unblock Task 2: permuted row-slice — slice output-rows [n0,n0+n_slice)
// then apply the Llama NEOX Q/K un-permute (perm has size n_slice). Used for the
// Q and K slices of the fused attn_qkv (V is never permuted → use the plain
// slicer above). An EMPTY perm means "slice only, no permute" (non-llama arch).
//
// THE BIGGEST-RISK PATH (plan Self-Review #1): the row-shuffle must happen on
// the QUANT superblock-rows BEFORE dequant, never on a flat fp16 buffer.
//   - Q4_K/Q6_K: each output row is a contiguous (K/256)*block_bytes span, so we
//     hand a slice-view to upload_quant_dense_permuted, which byte-shuffles rows
//     then uploads the quant (no dequant). This is the EXACT same row-shuffle the
//     split-tensor llama path uses on attn_q/attn_k (dense_transformer.cpp:146-151).
//   - Q5_K/Q8_0: upload_quant_dense_permuted hard-fails these. But the row is
//     still a contiguous superblock span (Q5_K = 176 B/superblock, K/256 per row),
//     so we byte-shuffle the slice's rows into a host staging buffer FIRST, point
//     a GgufTensorInfo at it, then upload_quant_dense_auto (which dequants the
//     ALREADY-un-permuted superblocks to fp16). Same byte-exact shuffle, just
//     before the dequant instead of inside the quant uploader.
inline DenseQuantPtr upload_quant_dense_row_slice_permuted(
        DeviceAllocator& alloc, const GgufTensorInfo* t,
        uint64_t n0, uint64_t n_slice,
        std::vector<void*>& owned, std::string& err,
        const std::vector<uint32_t>& perm) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    const uint64_t K = t->shape[0], N = t->shape[1];
    if (t->n_dims != 2 || K == 0 || N == 0 || n0 + n_slice > N) {
        err = std::string("row_slice_perm '") + std::string(t->name) + "': bad geometry";
        return out;
    }
    if (!perm.empty() && perm.size() != n_slice) {
        err = std::string("row_slice_perm '") + std::string(t->name) +
              "': perm size " + std::to_string(perm.size()) +
              " != n_slice " + std::to_string(n_slice);
        return out;
    }
    // No permute requested → identical to the plain slicer.
    if (perm.empty())
        return upload_quant_dense_row_slice(alloc, t, n0, n_slice, owned, err);

    if (t->dtype == DType::kF16) {
        err = std::string("row_slice_perm '") + std::string(t->name) +
              "': F16 fused slice unsupported";
        return out;
    }
    const uint64_t row_bytes = t->nbytes / N;
    if (row_bytes * N != t->nbytes) {
        err = std::string("row_slice_perm '") + std::string(t->name) + "': nbytes % N != 0";
        return out;
    }
    // Slice-view onto the contiguous run of n_slice output rows.
    GgufTensorInfo s = *t;
    s.data     = t->data + n0 * row_bytes;
    s.nbytes   = n_slice * row_bytes;
    s.shape[1] = n_slice;

    // Q4_K/Q6_K: the existing permuted uploader byte-shuffles the rows of the
    // slice view and uploads the quant directly (no dequant). Identical to the
    // validated split-tensor attn_q/attn_k path.
    if (s.dtype == DType::kQ4_K || s.dtype == DType::kQ6_K)
        return upload_quant_dense_permuted(alloc, &s, owned, err, perm);

    // Q5_K/Q8_0 (device dequant) and the host-fallback quants (Q4_1/Q5_0/Q5_1/
    // Q2_K/Q3_K): byte-shuffle the superblock-rows in a host staging buffer (dest
    // row i ← src row perm[i]), then dequant-to-fp16 the un-permuted superblocks
    // via upload_quant_dense_auto. Each output row is a contiguous whole-superblock
    // span (row_bytes = nbytes/N), so the row-shuffle is a pure byte move for ANY
    // block quant — no requant, no dtype-specific unpacking here.
    if (s.dtype == DType::kQ5_K || s.dtype == DType::kQ8_0 ||
        is_host_fallback_dtype(s.dtype)) {
        std::vector<uint8_t> staging(s.nbytes);
        const uint8_t* src = s.data;
        for (uint64_t i = 0; i < n_slice; ++i)
            std::memcpy(staging.data() + i * row_bytes,
                        src + uint64_t(perm[i]) * row_bytes, row_bytes);
        GgufTensorInfo sp = s;
        sp.data = staging.data();   // host buffer; upload_quant_dense_auto memcpys it before staging goes out of scope
        return upload_quant_dense_auto(alloc, &sp, owned, err);
    }
    err = std::string("row_slice_perm '") + std::string(t->name) +
          "': dtype " + std::string(type_name(s.dtype)) + " unsupported";
    return out;
}

// P3a: row-permuted weight upload — the Llama Q/K un-permute. Reorders the N
// output rows (dest row i ← src row perm[i]) in a host staging copy, then
// uploads. For Q4_K/Q6_K each output row is a contiguous (K/256)×block_bytes
// byte span (ggml lays out the K superblocks contiguously per output column),
// so the shuffle is byte-exact — no requant. F16 applies perm to the output
// index during the existing [N,K]→[K,N] transpose. `perm` must have size N.
// Used only for attn_q/attn_k when arch == kLlama3 (see dense_transformer.cpp).
inline DenseQuantPtr upload_quant_dense_permuted(DeviceAllocator& alloc,
                                                 const GgufTensorInfo* t,
                                                 std::vector<void*>& owned,
                                                 std::string& err,
                                                 const std::vector<uint32_t>& perm,
                                                 bool c32) {
    DenseQuantPtr out;
    if (!t) { err = "tensor not found"; return out; }
    const uint64_t K = t->shape[0];   // ggml: shape[0] = contiguous (K)
    const uint64_t N = t->shape[1];
    if (t->n_dims != 2 || K == 0 || N == 0 || perm.size() != N) {
        err = std::string("permute upload '") + std::string(t->name) +
              "': bad geometry or perm size";
        return out;
    }
    if (t->dtype == DType::kF16) {
        if (t->nbytes != K * N * sizeof(uint16_t)) {
            err = std::string("permute upload f16 '") + std::string(t->name) + "': geometry";
            return out;
        }
        std::vector<uint16_t> staging(K * N);
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        for (uint64_t n = 0; n < N; ++n) {
            const uint64_t s = perm[n];
            for (uint64_t k = 0; k < K; ++k)
                staging[k * N + n] = src[s * K + k];   // permuted + transposed [K,N]
        }
        void* d = alloc.malloc(t->nbytes);
        if (!d) { err = "malloc failed"; return out; }
        alloc.h2d(d, staging.data(), t->nbytes);
        owned.push_back(d);
        out.p = d; out.dt = DType::kF16;
        return out;
    }
    // Q5_K / Q8_0 / the host-fallback quants (2026-11-08, found by the generic mini oracle: every Llama / Mistral / Granite
    // Q8_0 or Q5_K file was refused here): the same byte-exact row shuffle (each output row is a contiguous whole-block
    // span), then the upload every other weight of that dtype takes (LQ -> upload_quant_dense_auto) -- what the
    // tensor-parallel row_slice_perm above already did.
    if (t->dtype == DType::kQ5_K || t->dtype == DType::kQ8_0 || is_host_fallback_dtype(t->dtype)) {
        const uint64_t rb = t->nbytes / N;
        if (rb * N != t->nbytes) {
            err = std::string("permute upload '") + std::string(t->name) + "': nbytes not divisible by N rows";
            return out;
        }
        std::vector<uint8_t> staging(t->nbytes);
        for (uint64_t i = 0; i < N; ++i)
            std::memcpy(staging.data() + i * rb, t->data + uint64_t(perm[i]) * rb, rb);
        GgufTensorInfo sp = *t;
        sp.data = staging.data();   // host buffer; upload_quant_dense_auto copies it before staging goes out of scope
        return upload_quant_dense_auto(alloc, &sp, owned, err, c32);
    }
    if (t->dtype != DType::kQ4_K && t->dtype != DType::kQ6_K) {
        err = std::string("permute upload '") + std::string(t->name) +
              "': dtype " + std::string(type_name(t->dtype)) +
              " unsupported (Q4_K/Q5_K/Q6_K/Q8_0/F16 and the host-fallback quants)";
        return out;
    }
    const uint64_t row_bytes = t->nbytes / N;
    if (row_bytes * N != t->nbytes) {
        err = std::string("permute upload '") + std::string(t->name) +
              "': nbytes not divisible by N rows";
        return out;
    }
    std::vector<uint8_t> staging(t->nbytes);
    const auto* src = reinterpret_cast<const uint8_t*>(t->data);
    for (uint64_t i = 0; i < N; ++i)
        std::memcpy(staging.data() + i * row_bytes, src + perm[i] * row_bytes, row_bytes);
    // the c32 streams are built from the row-shuffled blocks (the un-permute is a row move, the repack a layout move)
    if (c32 && t->dtype == DType::kQ6_K &&
        upload_q6k_c32(alloc, staging.data(), uint32_t(K), uint32_t(N), out, owned))
        return out;
    if (c32 && t->dtype == DType::kQ4_K &&
        upload_q4k_c32(alloc, staging.data(), uint32_t(K), uint32_t(N), out, owned))
        return out;
    void* d = alloc.malloc(t->nbytes);
    if (!d) { err = "malloc failed"; return out; }
    alloc.h2d(d, staging.data(), t->nbytes);
    owned.push_back(d);
    out.p = d; out.dt = t->dtype;
    return out;
}

// P2 Task 4 (dense-only addition): the Q6_K SLM-slab GEMV variants
// (gemv_q6_K_slm / gemv_q6_K_slm_q8, taken for N >= 2048) stage a
// N_PER_WG(16) × (K/256) × 210 B weight slab in SLM.  At K = 12288 (qwen3
// ffn_down) that is 157.5 KiB > the 128 KiB WG SLM limit → the launch fails
// with UR_RESULT_ERROR_OUT_OF_RESOURCES.  Crown shapes (K ≤ 4096 → ≤ 52.5
// KiB) never hit this, so the kernel files stay untouched (iron rule 1);
// the dense path routes big-K Q6_K decode GEMVs through the scalar
// gemm_q6_K at M=1 instead (its SLM is M×K halfs = 24 KiB at K=12288).
inline bool q6k_slm_gemv_fits(uint32_t K) {
    constexpr uint32_t kWgSlmBytes = 128u * 1024u;
    return 16u * (K / 256u) * 210u <= kWgSlmBytes;       // sizeof(block_q6_K)=210
}
inline bool q6k_slm_gemv_q8_fits(uint32_t K) {
    constexpr uint32_t kWgSlmBytes = 128u * 1024u;
    // slab + staged q8 stream (qs words + d per 32-elem block)
    return 16u * (K / 256u) * 210u + (K / 32u) * (32u + 4u) <= kWgSlmBytes;
}

// P3b Task 1: int-dot Q6_K decode GEMV for the big-K ffn_down shape (K=12288),
// where the whole-column SLM slab does NOT fit so the dense path fell back to
// scalar gemm_q6_K at M=1 (140 GB/s, the profiled #1 decode bottleneck).
//
// STATUS (2026-06-10): the int-dot port is correctness-verified but MEASURES
// SLOWER than the scalar cliff it was meant to replace (~75 GB/s vs 140 GB/s),
// so it is kept DEFAULT-OFF. Root cause: the SAME int-dot Q6_K math hits
// 226 GB/s at the lm_head shape (K=4096, N=151936 → ~9.5k WGs) but only
// ~75 GB/s here (K=12288, N=4096 → 128 WGs) — the per-byte Q6_K dequant is
// ALU-bound and the big-K/small-N aspect ratio leaves too few output columns
// to hide the 48-super-block serial K-reduction. dp4a does not help a
// dequant-bound kernel; beating the cliff needs split-K cross-WG reduction or
// a repacked Q6_K layout, both out of Task-1 scope (see the plan BLOCKED note).
// Opt IN for A/B with IE_Q6K_KTILED=1; default keeps the proven gemm_q6_K path.
inline bool q6k_ktiled_enabled() {
    static const bool on = std::getenv("IE_Q6K_KTILED") != nullptr;
    return on;
}

// Per-model opt-in to oneDNN matmul on the prefill dequant→gemm path. The
// qwen35 dense-hybrid sets this true (oneDNN is ~1.65x faster at its shapes and
// it has no bit-exact gate); crown/qwen3-dense leave it false to preserve their
// bit-exact PPL gates (gemm_fp16). Process-global — one model loaded at a time.
inline bool& prefer_onednn() { static bool v = false; return v; }

// P-B (multi-GPU): the gemv_q_T prefill scratch (dequant→gemm) must be PER
// DEVICE — a process-global static buffer allocated on the first device and then
// touched by a kernel on a second device faults it (UR_RESULT_ERROR_DEVICE_LOST).
// Keyed by the queue's device. The registry is locked (P4 B10: the crown split's
// request lanes run the two cards' stages on two threads at once); each entry is
// then used only by its own device's thread. Single-GPU is unchanged (one entry,
// same grow-on-demand behavior). Also the c32 decode branch's Q8_1 row (2026-10-28).
struct GemvPrefillScratch {
    sycl::half* bt = nullptr; uint64_t bt_cap = 0;   // [K,N] dequanted weight
    float*      c  = nullptr; uint64_t c_cap  = 0;   // [T+8,N] fp32 gemm output
    void*       q8 = nullptr; uint64_t q8_cap = 0;   // [T*K/32] block_q8_1x (batched verify, c32 rows)
};
inline GemvPrefillScratch& gemv_prefill_scratch(sycl::queue& q) {
    // Heap-allocated entries → stable addresses across cache growth. Leaked at
    // process exit (process-lifetime scratch, like the statics it replaces).
    static std::vector<std::pair<sycl::device, GemvPrefillScratch*>> cache;
    static std::mutex mu;
    const sycl::device d = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    for (auto& e : cache) if (e.first == d) return *e.second;
    cache.emplace_back(d, new GemvPrefillScratch{});
    return *cache.back().second;
}

// Dispatch GEMV by quant dtype.  [copied: qwen36.cpp:246-252, + F16 branch
// + the big-K Q6_K reroute documented above]
inline sycl::event gemv_q(sycl::queue& q, const sycl::half* A, DenseQuantPtr W,
                          sycl::half* y, uint32_t K, uint32_t N,
                          const std::vector<sycl::event>& deps = {}) {
    if (W.kq_lo) {   // FIRST: a c32 Q4_K weight has no AoS blocks (W.p is null)
        // c32 (2026-10-28): the fp16 activation quantized to one Q8_1 row in the per-device scratch (the decode step
        // normally hands gemv_q_i8 a ready x_q8 and never comes here), then the int-dot kernel at T = 1.
        GemvPrefillScratch& scr = gemv_prefill_scratch(q);
        const uint64_t q8_need = (uint64_t(K) / 32) * sizeof(block_q8_1x);
        if (q8_need > scr.q8_cap) {
            if (scr.q8) { q.wait(); sycl::free(scr.q8, q); }   // (a queued kernel may still read the old scratch)
            scr.q8 = sycl::malloc_device(q8_need, q);
            scr.q8_cap = scr.q8 ? q8_need : 0;
        }
        if (!scr.q8) return {};   // unreachable in practice: the scratch is a few KB
        sycl::event qe = quantize_q8_1(q, A, scr.q8, K, deps);
        return c32_gemv(q, scr.q8, W, y, K, N, 1, {qe});
    }
    if (W.dt == DType::kQ4_K) return gemv_q4_K(q, A, W.p, y, K, N, deps);
    if (W.dt == DType::kQ6_K) {
        if (N >= 2048 && !q6k_slm_gemv_fits(K))
            return gemm_q6_K(q, A, W.p, y, /*M=*/1, K, N, deps);
        return gemv_q6_K(q, A, W.p, y, K, N, deps);
    }
    if (W.dt == DType::kF16)
        return gemv_fp16(q, A, static_cast<const sycl::half*>(W.p), y, K, N,
                         deps);
    if (W.dt == DType::kEXL3)
        return gemv_exl3_forward(q, A, W.p,
                                 static_cast<const sycl::half*>(W.suh),
                                 static_cast<const sycl::half*>(W.svh),
                                 y, K, N, W.bits, deps);
    return {};  // unreachable: upload_quant_dense hard-fails other dtypes
}

// P1a (2026-06-09): integer-dot decode dispatch.  `x_q8` (when non-null)
// holds quantize_q8_1 of the SAME vector as `x` — caller quantizes once per
// unique activation vector and reuses it across that vector's GEMVs.  Q4_K
// routes through the dp4a GEMV; other dtypes fall back to the fp16 path.
// [copied: qwen36.cpp:259-270]
inline bool q8_decode_enabled() {
    // v1.5-C: default ON (quality-verified; quant rides the attn_norm
    // launch).  Opt out with IE_NO_Q8_DECODE=1.
    static const bool off = std::getenv("IE_NO_Q8_DECODE") != nullptr;
    return !off;
}
inline sycl::event gemv_q_i8(sycl::queue& q, const sycl::half* x,
                             const void* x_q8, DenseQuantPtr W, sycl::half* y,
                             uint32_t K, uint32_t N) {
    if (x_q8 && W.kq_lo)   // c32 (2026-10-28): the decode step's ready Q8_1 row straight into the int-dot kernel
        return c32_gemv(q, x_q8, W, y, K, N, 1);
    if (x_q8 && W.dt == DType::kQ4_K) {
        // IE_Q4K_SOA_V2: coalesced-load SoA int-dot decode kernel (numerics ==
        // gemv_q4_K_q8). Only when the loader repacked this weight; else AoS.
        if (q4k_soa_v2_enabled() && W.soa_q4_q)
            return gemv_q4_K_soa_q8_v2(
                q, x_q8,
                static_cast<const uint8_t*>(W.soa_q4_q),
                static_cast<const int8_t*>(W.soa_q4_sc),
                static_cast<const int8_t*>(W.soa_q4_mn),
                static_cast<const uint16_t*>(W.soa_q4_d),
                static_cast<const uint16_t*>(W.soa_q4_dmin),
                y, K, N);
        return gemv_q4_K_q8(q, x_q8, W.p, y, K, N);
    }
    return gemv_q(q, x, W, y, K, N);
}

// Multi-token: dispatch the best multi-row kernel we have for this dtype.
// For Q4_K we use gemm_q4_K with M_TILE=8 chunks (amortizes the weight-read
// cost 8× across rows). For other dtypes (Q6_K) we fall back to a serial
// gemv_q loop until those grow a multi-row variant.
// [copied: qwen36.cpp:275-383, + F16 branch; the ESIMD prefill switch is
//  omitted — iron rule 4 says never touch those paths, the dense path
//  always uses gemm_q4_K_xmx]
// P-B (multi-GPU): the gemv_q_T prefill scratch (dequant→gemm) must be PER
// DEVICE — a process-global static buffer allocated on the first device and then
// touched by a kernel on a second device faults it (UR_RESULT_ERROR_DEVICE_LOST).
// Keyed by the queue's device. The registry is locked (P4 B10: the crown split's
// request lanes run the two cards' stages on two threads at once); each entry is
// then used only by its own device's thread. Single-GPU is unchanged (one entry,
// same grow-on-demand behavior).
// (GemvPrefillScratch / gemv_prefill_scratch moved above gemv_q on 2026-10-28: the c32 decode branch uses them too.)

inline sycl::event gemv_q_T(sycl::queue& q, const sycl::half* A,
                            DenseQuantPtr W, sycl::half* y,
                            uint32_t K, uint32_t N, uint32_t T,
                            const std::vector<sycl::event>& deps = {}) {
    if (T == 0) return {};
    if (T == 1) return gemv_q(q, A, W, y, K, N, deps);
    if (W.kq_lo) {
        // c32 (2026-10-28): T >= 64 with the GEMM shape -> the dequant-to-Bt + fp16 XMX GEMM route (as the AoS E1 path
        // below, with dequant_q6k_c32_to_Bt); any other T -> the int-dot kernel over T quantized rows (16 rows a pass).
        GemvPrefillScratch& scr = gemv_prefill_scratch(q);
        static const bool deq_off = std::getenv("IE_NO_DEQ_FP16") != nullptr;
        if (!deq_off && T >= 64 && (N % 64 == 0) && (K % 256 == 0)) {
            const uint64_t bt_need = uint64_t(K) * N;
            const uint64_t c_need = (uint64_t(T) + 8) * N;   // +8: gemm_fp16's TM=8 tile may overrun
            if (bt_need > scr.bt_cap) {
                if (scr.bt) { q.wait(); sycl::free(scr.bt, q); }   // (a queued kernel may still read it)
                scr.bt = sycl::malloc_device<sycl::half>(bt_need, q);
                scr.bt_cap = scr.bt ? bt_need : 0;
            }
            if (c_need > scr.c_cap) {
                if (scr.c) { q.wait(); sycl::free(scr.c, q); }
                scr.c = sycl::malloc_device<float>(c_need, q);
                scr.c_cap = scr.c ? c_need : 0;
            }
            if (scr.bt && scr.c) {
                sycl::event e = c32_to_Bt(q, W, scr.bt, K, N, deps);
                static const bool onednn_env = std::getenv("IE_ONEDNN") != nullptr;
                if (onednn_env || prefer_onednn())
                    return gemm_fp16_onednn(q, A, scr.bt, y, T, N, K, {e});
                e = gemm_fp16(q, A, scr.bt, scr.c, T, N, K, {e});
                return cast_fp32_to_fp16(q, scr.c, y, uint64_t(T) * N, {e});
            }
            // scratch allocation failed -> the int-dot rows below (always possible)
        }
        const uint64_t q8_need = (uint64_t(T) * K / 32) * sizeof(block_q8_1x);
        if (q8_need > scr.q8_cap) {
            if (scr.q8) { q.wait(); sycl::free(scr.q8, q); }
            scr.q8 = sycl::malloc_device(q8_need, q);
            scr.q8_cap = scr.q8 ? q8_need : 0;
        }
        if (!scr.q8) return {};
        sycl::event qe = quantize_q8_1(q, A, scr.q8, uint32_t(uint64_t(T) * K), deps);
        return c32_gemv(q, scr.q8, W, y, K, N, T, {qe});
    }
    // Spec-decode VERIFY (small T): batched int-dot W4A8 — read each Q4_K column
    // ONCE, dot against T staged Q8_1 activation rows.  Amortizes weight BW over
    // T instead of the T-independent XMX/dequant restream the prefill path uses
    // (a 4-token verify there costs ~16× a decode step). Only fires for small T
    // (2..16), which normal prefill never produces (T=256/512) and decode is
    // T==1 → the validated prefill/decode paths are byte-identical. Per-device
    // Q8_1 scratch sized [T*K/32]. Opt-out IE_QWEN35_NO_BATCHED_VERIFY=1.
    {
        static const bool batched_off =
            std::getenv("IE_QWEN35_NO_BATCHED_VERIFY") != nullptr;
        if (!batched_off && W.dt == DType::kQ4_K && T >= 2 && T <= 16 &&
            (K % 32 == 0)) {
            // ISUM-elimination variant (IE_QWEN35_VERIFY_ISUM): quantize to
            // block_q8_1s (carries per-16 half-block sums s0/s1) and run the new
            // gemv_q4_K_q8s_batched, which drops the redundant per-column isum
            // dp4a — ~half the inner dp4a, the only ALU lever that survives at
            // T=4 (XMX was slower). Lossless-gated; opt-in while A/B-ing.
            // Default ON (strictly better: ~+9% spec, lossless, new kernel that
            // touches nothing shared). Opt-out IE_QWEN35_NO_VERIFY_ISUM for A/B.
            static const bool use_isum =
                std::getenv("IE_QWEN35_NO_VERIFY_ISUM") == nullptr;
            GemvPrefillScratch& scr = gemv_prefill_scratch(q);
            const uint64_t blk_sz =
                use_isum ? sizeof(block_q8_1s) : sizeof(block_q8_1x);
            const uint64_t q8_need = (uint64_t(T) * K / 32) * blk_sz;
            if (q8_need > scr.q8_cap) {
                if (scr.q8) sycl::free(scr.q8, q);
                scr.q8 = sycl::malloc_device(q8_need, q);
                scr.q8_cap = scr.q8 ? q8_need : 0;
            }
            if (scr.q8) {
                if (use_isum) {
                    sycl::event qe =
                        quantize_q8_1s(q, A, scr.q8, uint64_t(T) * K, deps);
                    return gemv_q4_K_q8s_batched(q, scr.q8, W.p, y, K, N, T, {qe});
                }
                sycl::event qe =
                    quantize_q8_1(q, A, scr.q8, uint32_t(uint64_t(T) * K), deps);
                return gemv_q4_K_q8_batched(q, scr.q8, W.p, y, K, N, T, {qe});
            }
            // scratch alloc failed → fall through to the prefill path
        }
    }
    if (W.dt == DType::kF16) {
        // F16 weights were transposed to [K, N] at load — gemm_fp16 consumes
        // them DIRECTLY as B.  fp32 C scratch + cast, like the E1 path.
        static const bool gemm_ok_env = std::getenv("IE_NO_XMX") == nullptr;
        const bool gemm_ok = gemm_ok_env && (N % 64 == 0) && (K % 256 == 0);
        if (gemm_ok && prefer_onednn()) {
            // qwen35: F16 weights (dequanted Q5_K/Q8_0, alpha/beta) go straight
            // through oneDNN too — it outputs fp16 directly (no c_scr/cast).
            return gemm_fp16_onednn(q, A, static_cast<const sycl::half*>(W.p),
                                    y, T, N, K, deps);
        }
        if (gemm_ok) {
            GemvPrefillScratch& scr = gemv_prefill_scratch(q);   // per-device
            // +8 rows: gemm_fp16's joint_matrix_store writes full TM=8 row
            // tiles whose origin is < M, so the last tile may overrun.
            const uint64_t c_need = (uint64_t(T) + 8) * N;
            if (c_need > scr.c_cap) {
                if (scr.c) sycl::free(scr.c, q);
                scr.c = sycl::malloc_device<float>(c_need, q);
                scr.c_cap = scr.c ? c_need : 0;
            }
            if (scr.c) {
                sycl::event e = gemm_fp16(
                    q, A, static_cast<const sycl::half*>(W.p), scr.c, T, N, K,
                    deps);
                return cast_fp32_to_fp16(q, scr.c, y, uint64_t(T) * N, {e});
            }
            // scratch allocation failed → fall through to the serial loop
        }
        sycl::event last;
        for (uint32_t t = 0; t < T; ++t) {
            const sycl::half* a_t = A + uint64_t(t) * K;
            sycl::half*       y_t = y + uint64_t(t) * N;
            last = (t == 0)
                ? gemv_fp16(q, a_t, static_cast<const sycl::half*>(W.p), y_t,
                            K, N, deps)
                : gemv_fp16(q, a_t, static_cast<const sycl::half*>(W.p), y_t,
                            K, N);
        }
        return last;
    }
    // E1 (docs/prefill_attack_plan_2026-06-09.md): at prefill sizes, dequant
    // the whole weight matrix to an fp16 scratch once and run the dense
    // gemm_fp16 instead of the fused Q4_K/Q6_K XMX path.  The fused path
    // re-streams quant blocks per 16-row slice at ~53 GB/s effective; the
    // dequant+dense route matches Intel's B70 finding in llama.cpp PR #22147.
    // Kill switch for A/B benching: IE_NO_DEQ_FP16=1.
    static const bool deq_fp16_disabled = std::getenv("IE_NO_DEQ_FP16") != nullptr;
    if (!deq_fp16_disabled && T >= 64 &&
        (W.dt == DType::kQ4_K || W.dt == DType::kQ6_K) &&
        (N % 64 == 0) && (K % 256 == 0)) {
        // Per-device device scratch (multi-GPU safe), grown on demand. Host is
        // single-threaded and the queue is in-order, so reuse across back-to-back
        // projections is race-free.
        GemvPrefillScratch& scr = gemv_prefill_scratch(q);
        const uint64_t bt_need = uint64_t(K) * N;
        // +8 rows: gemm_fp16's joint_matrix_store writes full TM=8 row tiles
        // whose origin is < M, so the last tile may overrun by up to 7 rows.
        const uint64_t c_need = (uint64_t(T) + 8) * N;
        if (bt_need > scr.bt_cap) {
            if (scr.bt) sycl::free(scr.bt, q);
            scr.bt = sycl::malloc_device<sycl::half>(bt_need, q);
            scr.bt_cap = scr.bt ? bt_need : 0;
        }
        if (c_need > scr.c_cap) {
            if (scr.c) sycl::free(scr.c, q);
            scr.c = sycl::malloc_device<float>(c_need, q);
            scr.c_cap = scr.c ? c_need : 0;
        }
        if (scr.bt && scr.c) {
            sycl::event e = (W.dt == DType::kQ4_K)
                ? dequant_q4_K_to_Bt(q, W.p, scr.bt, K, N, deps)
                : dequant_q6_K_to_Bt(q, W.p, scr.bt, K, N, deps);
            // P1b (2026-06-10): oneDNN matmul kept opt-IN (IE_ONEDNN=1),
            // same as the qwen36.cpp original.
            static const bool onednn_env = std::getenv("IE_ONEDNN") != nullptr;
            if (onednn_env || prefer_onednn())
                return gemm_fp16_onednn(q, A, scr.bt, y, T, N, K, {e});
            e = gemm_fp16(q, A, scr.bt, scr.c, T, N, K, {e});
            return cast_fp32_to_fp16(q, scr.c, y, uint64_t(T) * N, {e});
        }
        // scratch allocation failed → fall through to the fused path
    }
    if (W.dt == DType::kQ4_K) {
        // M_TILE for the XMX path — bumped 8 → 16 (2026-05-05) when
        // gemm_q4_K_xmx grew M_GROUPS_MAX=2 (TM=8 stacked twice).  Each
        // 16-row launch reuses the same B_smem dequant for both 8-row
        // groups, so weight-read amortization doubles vs M_TILE=8.
        // Scalar fallback (gemm_q4_K) still has M_TILE=8 (its own cap).
        constexpr uint32_t M_TILE_XMX = 16;
        static const bool xmx_disabled = std::getenv("IE_NO_XMX") != nullptr;
        const bool use_xmx = !xmx_disabled && (N % 64 == 0) && (K % 256 == 0);
        // E2b: scalar gemm_q4_K now tiles M in-kernel (grid dim 0) — one
        // launch for the whole T instead of T/32 underoccupied launches.
        if (!use_xmx) return gemm_q4_K(q, A, W.p, y, T, K, N, deps);
        sycl::event last;
        for (uint32_t m = 0; m < T; m += M_TILE_XMX) {
            const uint32_t mc = std::min(M_TILE_XMX, T - m);
            const sycl::half* a_t = A + uint64_t(m) * K;
            sycl::half*       y_t = y + uint64_t(m) * N;
            last = (m == 0) ? gemm_q4_K_xmx(q, a_t, W.p, y_t, mc, K, N, deps)
                            : gemm_q4_K_xmx(q, a_t, W.p, y_t, mc, K, N);
        }
        return last;
    }
    if (W.dt == DType::kQ6_K) {
        constexpr uint32_t M_TILE_XMX    = 16;
        constexpr uint32_t M_TILE_SCALAR = 32;
        static const bool xmx_disabled = std::getenv("IE_NO_XMX") != nullptr;
        const bool use_xmx = !xmx_disabled && (N % 64 == 0) && (K % 256 == 0);
        // Scalar gemm_q6_K stages an M×K fp16 A-tile in SLM — clamp M so the
        // tile fits the 128 KiB WG budget at big K (qwen3 ffn_down K=12288
        // would need 768 KiB at M=32).  XMX tiling is unaffected.
        const uint32_t m_scalar_fit = std::max<uint32_t>(
            1u, (128u * 1024u) / (uint32_t(sizeof(sycl::half)) * K));
        // gemm_q6_K's internal M_TILE cap is 8 (src/ops/gemv_q6k.cpp:531)
        constexpr uint32_t M_CAP_Q6K_SCALAR = 8u;
        const uint32_t M_TILE =
            use_xmx ? M_TILE_XMX : std::min({M_TILE_SCALAR, m_scalar_fit, M_CAP_Q6K_SCALAR});
        sycl::event last;
        for (uint32_t m = 0; m < T; m += M_TILE) {
            const uint32_t mc = std::min(M_TILE, T - m);
            const sycl::half* a_t = A + uint64_t(m) * K;
            sycl::half*       y_t = y + uint64_t(m) * N;
            if (use_xmx) {
                last = (m == 0) ? gemm_q6_K_xmx(q, a_t, W.p, y_t, mc, K, N, deps)
                                : gemm_q6_K_xmx(q, a_t, W.p, y_t, mc, K, N);
            } else {
                last = (m == 0) ? gemm_q6_K(q, a_t, W.p, y_t, mc, K, N, deps)
                                : gemm_q6_K(q, a_t, W.p, y_t, mc, K, N);
            }
        }
        return last;
    }
    if (W.dt == DType::kEXL3) {
        // Decode each ALU-bound trellis tile once and MAC it across the prefill
        // batch. Keep the original per-row path as a diagnostic rollback.
        static const bool batched =
            std::getenv("IE_EXL3_NO_BATCHED_PREFILL") == nullptr;
        if (batched)
            return gemm_exl3(q, A, W.p,
                             static_cast<const sycl::half*>(W.suh),
                             static_cast<const sycl::half*>(W.svh),
                             y, T, K, N, W.bits, deps);
        // else fall through to the per-token loop below (unchanged path).
    }
    // Other dtype fallback: scalar per-row loop.
    sycl::event last;
    for (uint32_t t = 0; t < T; ++t) {
        const sycl::half* a_t = A + uint64_t(t) * K;
        sycl::half*       y_t = y + uint64_t(t) * N;
        last = (t == 0) ? gemv_q(q, a_t, W, y_t, K, N, deps)
                        : gemv_q(q, a_t, W, y_t, K, N);
    }
    return last;
}

}  // namespace dense
}  // namespace ie
