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

struct Raon1Bundle {
    DeviceAllocator      alloc;          // one card (the first the engine sees)
    Raon1Config          cfg;
    Raon1Gpu             model;          // reads the Engine's GgufReader (the embedding rows): it lives as long as the Engine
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
