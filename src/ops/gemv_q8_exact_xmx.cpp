#include "ie/gemv_q8_exact_xmx.hpp"
#include "ie/kernel_profiler.hpp"
#include "ie/quant_blocks.hpp"
#include <stdexcept>

// Intel SIMD16 signed DPAS: M8 x K32 x N16. ABI as in exp-xmx-gemv.
using V8S = short __attribute__((ext_vector_type(8)));
using V8I = int __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL V8I intel_sub_group_i8_i8_matrix_mad_k32(V8S, V8I, V8I);
#else
inline V8I intel_sub_group_i8_i8_matrix_mad_k32(V8S, V8I, V8I c) { return c; }
#endif

namespace ie {
using Half = sycl::half;

// Each WG computes 8 rows x 16 output columns. The 16 subgroups split K by
// *production lane residue*, not by contiguous ranges. One transpose through
// SLM (8 KiB, no global workspace) restores lane=residue for the final sum.
sycl::event gemv_q8_exact_xmx(sycl::queue& q, const void* quantized, const int8_t* w, const uint16_t* d,
         Half* y, unsigned K, unsigned N, unsigned T) {
    if (!q27_xmx_shape(K, N) || T < 6 || T > 16) throw std::invalid_argument("unsupported Q8 exact XMX shape");
    auto* x = static_cast<const block_q8_1x*>(quantized);
    const unsigned NB = K / 32;
    return ps(q, "q8_exact_xmx", [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tile(8 * 16 * 16, h);
        h.parallel_for(sycl::nd_range<1>(((T + 7) / 8) * (N / 16) * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                unsigned lane = sg.get_local_linear_id(), residue = sg.get_group_linear_id();
                unsigned base = (it.get_group(0) % (N / 16)) * 16;
                unsigned row = (it.get_group(0) / (N / 16)) * 8;
                float acc[8] = {};
                for (unsigned b = residue; b < NB; b += 16) {
                    V8I weights; V8S acts = 0;
                    const int* words = reinterpret_cast<const int*>(w + (base + lane) * K + b * 32);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) weights[i] = words[i];
                    #pragma unroll
                    for (unsigned m = 0; m < 8; ++m) if (row + m < T)
                        acts[m] = reinterpret_cast<const short*>(x[(row + m) * NB + b].qs)[lane];
                    V8I dots = intel_sub_group_i8_i8_matrix_mad_k32(acts, weights, V8I(0));
                    float dw = float(sycl::bit_cast<Half>(d[(base + lane) * NB + b]));
                    #pragma unroll
                    for (unsigned m = 0; m < 8; ++m) if (row + m < T)
                        acc[m] += dw * x[(row + m) * NB + b].d * float(dots[m]);
                }
                #pragma unroll
                for (unsigned m = 0; m < 8; ++m) tile[(m * 16 + residue) * 16 + lane] = acc[m];
                sycl::group_barrier(it.get_group());
                for (unsigned m = 0; m < 8 && row + m < T; ++m) {
                    float v = tile[(m * 16 + lane) * 16 + residue];
                    float r = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (!lane) y[(row + m) * N + base + residue] = Half(r);
                }
            });
    });
}

// Paired FFN leaf: one WG owns *all* rows for its 16 columns. Keep the two
// activation/dot temporaries sequential; only the weights and the 16 fp32
// partials per lane need to survive across the two M8 instructions.
sycl::event gemv_q8_exact_xmx_paired(sycl::queue& q, const void* quantized, const int8_t* w,
                                     const uint16_t* d, Half* y, unsigned K, unsigned N, unsigned T) {
    if (!q27_xmx_paired_shape(K, N, T)) throw std::invalid_argument("unsupported paired Q8 XMX shape");
    const auto* x = static_cast<const block_q8_1x*>(quantized);
    const unsigned NB = K / 32;
    return ps(q, "q8_exact_xmx_paired", [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tile(16 * 16 * 16, h); // 16 KiB, one transpose/barrier
        h.parallel_for(sycl::nd_range<1>((N / 16) * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                unsigned lane = sg.get_local_linear_id(), residue = sg.get_group_linear_id();
                unsigned base = it.get_group(0) * 16;
                float acc[16] = {};
                for (unsigned b = residue; b < NB; b += 16) {
                    V8I weights;
                    const int* words = reinterpret_cast<const int*>(w + (base + lane) * K + b * 32);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) weights[i] = words[i];
                    const float dw = float(sycl::bit_cast<Half>(d[(base + lane) * NB + b]));
                    #pragma unroll
                    for (unsigned half = 0; half < 2; ++half) {
                        V8S acts = 0;
                        #pragma unroll
                        for (unsigned m = 0; m < 8; ++m) {
                            unsigned row = 8 * half + m;
                            if (row < T) acts[m] = reinterpret_cast<const short*>(x[row * NB + b].qs)[lane];
                        }
                        V8I dots = intel_sub_group_i8_i8_matrix_mad_k32(acts, weights, V8I(0));
                        #pragma unroll
                        for (unsigned m = 0; m < 8; ++m) {
                            unsigned row = 8 * half + m;
                            if (row < T) acc[row] += dw * x[row * NB + b].d * float(dots[m]);
                        }
                    }
                }
                #pragma unroll
                for (unsigned m = 0; m < 16; ++m) if (m < T) tile[(m * 16 + residue) * 16 + lane] = acc[m];
                sycl::group_barrier(it.get_group());
                for (unsigned m = 0; m < T; ++m) {
                    float v = tile[(m * 16 + lane) * 16 + residue];
                    float r = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (!lane) y[m * N + base + residue] = Half(r);
                }
            });
    });
}

} // namespace ie
