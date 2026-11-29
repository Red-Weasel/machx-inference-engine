// SPDX-License-Identifier: Apache-2.0
// include/ie/ling32_engine.hpp -- Ling-3.2-air in the engine (src/engine/ling32_engine.cpp): the bundle the Engine owns
// and the native chat renderer (chat_template.jinja, text only).
#pragma once

#include "ie/engine.hpp"
#include "ie/ling32.hpp"
#include "ie/tokenizer.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ie {

struct Ling32Bundle {
    Ling32Model          model;
    Tokenizer            tok;
    std::vector<int32_t> live;           // the tokens the model has read (prefix reuse)
    std::vector<int32_t> eos;            // <|role_end|> 156895 and the end of text 156892
    uint32_t             ctx   = 0;
    uint32_t             chunk = 1024;   // tokens per prompt chunk (--prefill-chunk)
    uint32_t             group = 16384;  // tokens per model call (eval runs a group's chunks layer by layer)
    bool                 reuse = true;   // --no-prompt-cache: every request reads its whole prompt
};

// chat_template.jinja with add_generation_prompt on and preserve_thinking at its default (true). `content` receives the
// byte ranges of the request's own text (a special token's spelling inside them stays text).
std::string ling32_render_chat(std::span<const ChatTurn> turns, std::string_view tools_json, bool thinking, std::string& err,
                               std::vector<std::pair<size_t, size_t>>* content = nullptr);

// The model's `<tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>` blocks without the line
// breaks between the tags (GLM's spelling, which parse_glm5_completion reads). Text outside the blocks is unchanged.
std::string ling32_compact_tool_calls(std::string_view text);

}  // namespace ie
