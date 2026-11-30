#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

namespace ie {
// Qwen27 TP2 per-card shapes only. No head or dual projection entry point.
struct Q27ProjectionShape { const char* name; unsigned k, n; };
inline constexpr Q27ProjectionShape q27_xmx_shapes[] = {
    {"ffn-gate/up(single)", 5120, 8704}, {"ffn-down", 8704, 5120},
    {"attn-q+gate", 5120, 6144}, {"dn-gate", 5120, 3072}, {"attn/dn-out", 3072, 5120}
};
inline constexpr bool q27_xmx_shape(unsigned k, unsigned n) {
    for (auto s : q27_xmx_shapes) if (s.k == k && s.n == n) return true;
    return false;
}
// In-order queue; quantized = T contiguous rows of K/32 block_q8_1x. T=6..16.
sycl::event gemv_q8_exact_xmx(sycl::queue&, const void* quantized, const int8_t* qs,
                              const uint16_t* d, sycl::half* y, unsigned K, unsigned N, unsigned T);
// Subset of the exact-XMX allowlist validated for the paired leaf.
inline constexpr bool q27_xmx_paired_shape(unsigned k, unsigned n, unsigned t) {
    return t >= 9 && t <= 16 && ((k == 5120 && n == 8704) || (k == 8704 && n == 5120));
}
sycl::event gemv_q8_exact_xmx_paired(sycl::queue&, const void* quantized, const int8_t* qs,
                                     const uint16_t* d, sycl::half* y, unsigned K, unsigned N, unsigned T);
} // namespace ie
