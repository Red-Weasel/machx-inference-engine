// SPDX-License-Identifier: Apache-2.0
// Raon-1 mini on one device, v0 (correctness before speed; checked against raon1_ref.hpp, the host reference).
//
// Placement (the Q4_K_M file fits one 32 GB card): every quantized matrix stays in its GGUF bytes on the device and is
// read by the raw kernels -- gemv_q4_K / gemv_q5_K / gemv_q6_K, qwen4_bank_gemv for Q8_0 / Q5_0 / Q4_0 (f16 activation,
// fp32 accumulate, f16 out); the experts are the GGUF [K, N, E] banks as they are. The small BF16 / F32 matrices (the RDA
// forget-gate pair, beta, the write gate, the mHC selectors, the router) and the MLA k_b / v_b are f32 on the device;
// vectors are f32. The embedding stays in the mmapped file (one row per token, dequantized on the host).
// State: per RDA layer a 128x128 f32 state per head and the three conv tails; per MLA layer an f32 cache of the normed
// latent (512) and the unrotated key part (64) per position.
// Every token of a call runs one kernel per step (no batching across experts yet): slow, simple, exact enough to compare.
#pragma once

#include "ie/dtype.hpp"
#include "ie/raon1.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ie {

class DeviceAllocator;
class GgufReader;

// The routed experts' down projection at one token, W8A8 (Q8_0) / W5A8 (Q5_0) over the GGUF blocks as they are: pick p of
// jobs [P][3] {row (unused), slot, ycell} reads activation row p of x_q8 (block_q8_1x, quantize_q8_1 over [P][K], K % 32 == 0,
// the same rule as qwen4_bank_gemv_grouped)
// and expert `slot`'s [K, N] slice at bank + slot * slot_bytes (column n = K/32 consecutive blocks); writes
// y[ycell * y_stride + n] (f16). Integer dots per 32-block, fp32 across blocks. False for any other type.
bool raon1_down_q8_grouped(sycl::queue& q, DType dt, const void* x_q8, const uint8_t* bank, uint64_t slot_bytes,
                           const int32_t* jobs, sycl::half* y, uint32_t y_stride, uint32_t K, uint32_t N, uint32_t P);

// The same projection over the experts' down weights with separate quants and scales (IE_RAON_DOWN_SOA): reorder each
// [K, N] slot in place once (Q8_0: qs [N][K], then d [N][K/32]; Q5_0: qs [N][K/32][16], qh [N][K/32] u32, d [N][K/32]),
// then the same jobs / rows / cells as raon1_down_q8_grouped with aligned 4-byte loads and int8 dots. N % 4 == 0, K % 32 == 0.
bool raon1_down_soa_reorder(sycl::queue& q, DType dt, uint8_t* bank, uint64_t slot_bytes, uint32_t K, uint32_t N, uint32_t E);
bool raon1_down_soa_grouped(sycl::queue& q, DType dt, const void* x_q8, const uint8_t* bank, uint64_t slot_bytes,
                            const int32_t* jobs, sycl::half* y, uint32_t y_stride, uint32_t K, uint32_t N, uint32_t P);
// One reordered slot as f16 [K, N] row-major (the f16 down of prompt pieces).
bool raon1_down_soa_to_kn(sycl::queue& q, DType dt, const uint8_t* slot, sycl::half* out, uint32_t K, uint32_t N);

// The experts' down for prompt pieces over the reordered slots on f16 DPAS (A16): jobs [J][4] {first row, rows <= 16, slot,
// first output row} over f16 rows x [*, K] (15 rows of slack after the last job); y [*, N] f16. N % 16, K % 32.
bool raon1_down_soa_f16d_tiles(sycl::queue& q, DType dt, const sycl::half* x, const uint8_t* bank, uint64_t slot_bytes,
                               const int32_t* jobs, sycl::half* y, uint32_t K, uint32_t N, uint32_t J);

class Raon1Gpu {
public:
    Raon1Gpu();
    ~Raon1Gpu();
    Raon1Gpu(const Raon1Gpu&) = delete;
    Raon1Gpu& operator=(const Raon1Gpu&) = delete;

    // n_layers: run only n layers (0 = all from first_layer; fewer skips the head: for checks on a small device).
    // first_layer > 0: a later stage of a layer split (layers [first_layer, first_layer + n)); its forward calls take the
    // previous stage's streams (x_in) instead of the embedding. The head is loaded only by the stage that ends the model.
    std::string load(DeviceAllocator& alloc, const GgufReader& g, const Raon1Config& c, uint32_t max_ctx, uint32_t n_layers = 0,
                     uint32_t first_layer = 0);
    uint32_t first_layer() const noexcept;
    uint32_t layer_count() const noexcept;
    void reset();                         // empty state, position 0 (the current lane)
    // Request lanes: each conversation's recurrent state, MLA caches and position in its own buffers (~50 MB + 8.1 KB a token
    // of max_ctx a lane). add_lanes grows to n lanes (new ones empty) and stops early when the card is full: returns the count.
    // select_lane makes lane i the one forward / reset / pos act on. Lane 0 exists after load.
    uint32_t add_lanes(uint32_t n);
    void select_lane(uint32_t i);
    uint32_t lane() const noexcept;
    uint32_t lane_count() const noexcept;
    // One token each for B distinct lanes (B <= 16) in one step (the batched decode): logits [B][vocab], l_out as forward's for
    // B rows. Each lane's position advances by one; the current lane stays selected.
    std::string forward_lanes(const int32_t* ids, const uint32_t* lanes, uint32_t B, float alpha, std::vector<float>* logits,
                              std::vector<float>* l_out = nullptr, const float* x_in = nullptr, std::vector<float>* x_out = nullptr);
    uint32_t pos() const noexcept;
    uint64_t device_bytes() const noexcept;

    // T tokens at the current position. logits: the last token's [vocab] (only with all layers). l_out: the streams after
    // each layer run, [n_layers][T][hc][hidden] (as raon1_ref's dump). experts: [n_layers][T][top_k], -1 in dense layers.
    // x_in / x_out (a layer split): the streams [T][hc][hidden] from the previous stage / after this stage's last layer.
    std::string forward(const int32_t* ids, uint32_t T, float effort_alpha, std::vector<float>* logits,
                        std::vector<float>* l_out = nullptr, std::vector<int32_t>* experts = nullptr,
                        const float* x_in = nullptr, std::vector<float>* x_out = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace ie
