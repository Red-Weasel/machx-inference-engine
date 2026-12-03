// SPDX-License-Identifier: Apache-2.0
// include/ie/raon1_engine.hpp -- Raon-1 mini in the engine (src/engine/raon1_engine.cpp): the bundle the Engine owns and
// the native chat renderer (the GGUF's chat template, text only).
#pragma once

#include "ie/allocator.hpp"
#include "ie/engine.hpp"
#include "ie/raon1.hpp"
#include "ie/raon1_gpu.hpp"
#include "ie/tokenizer.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ie {

// Raon-1 mini on one card, or as a layer split over two (IE_RAON_SPLIT=S with --gpus 2): layers [0, S) on the first card,
// [S, n) and the head on the second. Between the stages the streams [T][hc][hidden] f32 pass through the host. The stages
// run one after the other, so a split is not faster than one card: it is for when one card is too small.
class Raon1Pipe {
public:
    std::string load(DeviceAllocator& a0, DeviceAllocator* a1, const GgufReader& g, const Raon1Config& c, uint32_t max_ctx,
                     uint32_t split);
    bool split() const noexcept { return s1_ != nullptr; }
    void reset() { s0_.reset(); if (s1_) s1_->reset(); }
    uint32_t add_lanes(uint32_t n);
    void select_lane(uint32_t i) { s0_.select_lane(i); if (s1_) s1_->select_lane(i); }
    uint32_t pos() const noexcept { return s0_.pos(); }
    uint64_t device_bytes() const noexcept { return s0_.device_bytes() + (s1_ ? s1_->device_bytes() : 0); }
    std::string forward(const int32_t* ids, uint32_t T, float alpha, std::vector<float>* logits);
    std::string forward_lanes(const int32_t* ids, const uint32_t* lanes, uint32_t B, float alpha, std::vector<float>* logits);

private:
    Raon1Gpu s0_;
    std::unique_ptr<Raon1Gpu> s1_;
    std::vector<float> x_;   // the streams between the stages
};

struct Raon1Bundle {
    DeviceAllocator      alloc;          // the first card
    std::unique_ptr<DeviceAllocator> alloc2;   // the second card of a layer split (IE_RAON_SPLIT)
    Raon1Config          cfg;
    Raon1Pipe            model;          // reads the Engine's GgufReader (the embedding rows): it lives as long as the Engine
    Tokenizer            tok;
    // per request lane (Raon1Gpu::add_lanes): the tokens that lane has read (prefix reuse: a lane can only continue or restart)
    // and when it was last used (a request without a matching lane takes the least recently used one)
    std::vector<std::vector<int32_t>> lives = std::vector<std::vector<int32_t>>(1);
    std::vector<uint64_t> used = std::vector<uint64_t>(1, 0);
    uint64_t clock = 0;
    // with more than one lane: the scheduler that steps the decoding requests together (src/engine/raon1_engine.cpp); declared
    // last so it stops (joins its thread) before the model goes
    std::shared_ptr<struct Raon1Sched> sched;
    std::vector<int32_t> eos;            // <|im_end|>
    uint32_t             ctx = 0;
    bool                 reuse = true;   // --no-prompt-cache: every request reads its whole prompt
};

// The GGUF's chat template (Raon-1 mini's ChatML, Qwen-style XML tool calls) with add_generation_prompt on and
// truncate_history_thinking at its default (false): every assistant turn keeps its reasoning. `content` receives the byte
// ranges of the request's own text (a special token's spelling inside them stays text).
std::string raon1_render_chat(std::span<const ChatTurn> turns, std::string_view tools_json, bool thinking, std::string& err,
                              std::vector<std::pair<size_t, size_t>>* content = nullptr);

// The steering alpha for a request's reasoning_effort ("" = the model's default effort; 0 when the model has none).
float raon1_effort_alpha(const Raon1Config& c, std::string_view effort);

}  // namespace ie
