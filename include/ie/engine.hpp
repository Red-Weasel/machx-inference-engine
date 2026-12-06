// include/ie/engine.hpp — product-facing API: load once, generate with a
// streaming callback.  v1: one implicit session; server treats requests as
// stateless (reset + full-conversation prefill per request).
#pragma once
#include "ie/dn_ladder.hpp"
#include "ie/qwen4_vision.hpp"
#include "ie/ds4_vision.hpp"
#include "ie/allocator.hpp"
#include "ie/deltanet_state.hpp"
#include "ie/dense_transformer.hpp"
#include "ie/dense_tp.hpp"
#include "ie/qwen35_dense.hpp"
#include "ie/qwen35_split.hpp"
#include "ie/qwen35moe_split.hpp"
#include "ie/qwen35_tp.hpp"
#include "ie/qwen3moe.hpp"
#include "ie/qwen3moe_split.hpp"
#include "ie/qwen3moe_tp.hpp"
#include "ie/qwen3next.hpp"
#include "ie/gptoss.hpp"
#include "ie/gptoss_tp.hpp"
#include "ie/gemma4.hpp"
#include "ie/gguf.hpp"
#include "ie/kv_cache.hpp"
#include "ie/lanes_auto.hpp"
#include "ie/prefix_cache.hpp"
#include "ie/fleet_prefix_cache.hpp"
#include "ie/model_config.hpp"
#include "ie/qwen36.hpp"
#include "ie/tokenizer.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ie {

// DeepSeek-V4-Flash (kDeepSeek4) state, held behind an opaque handle so this
// header does not have to pull in deepseek4.hpp — the bound model, BOTH runtimes
// (single-card + tensor-parallel), the pinned host arena and the expert cache.
// Defined in engine.cpp; non-null only on the deepseek4 path.
struct Ds4Bundle;

// Qwen3.8-Flash-Next (kQwen4Exp) state, same opaque-handle pattern: config +
// one Qwen4ExpModel per card (1-GPU whole model, or the bit-identical 2-GPU
// layer-split pipeline). Defined in engine.cpp; non-null only on that path.
struct Q4eBundle;
struct Glm5Bundle;
// The crown split's (kQwen35Moe, Qwen35MoeSplitModel) request lanes at --parallel N > 1 (P4 B10): the lanes module and the
// arch's hooks. Defined in engine.cpp; non-null only there.
struct Q35mLanes;
// DeepSeek-V4.1-Flash (kDeepSeek41): a model DIRECTORY (safetensors), the resident two-card
// runtime, the tokenizer.json tokenizer and the V4.1 prompt format. src/engine/ds41_engine.cpp.
struct Ds41Bundle;
// MiMo-V2.6 (kMimo26): a model DIRECTORY (config.json model_type mimo_v2), the two-card forward, the tokenizer.json
// tokenizer and the checkpoint's chat template. src/engine/mimo26_engine.cpp (docs/mimo26/00_PORT_PLAN.md P3b).
struct Mimo26Bundle;
// Laguna-S-2.1 (kLaguna): the GGUF, the one-card runtime (LagunaModel), the GGUF's tokenizer and chat template.
// src/engine/laguna_engine.cpp (docs/laguna/00_PORT_PLAN.md P5).
struct LagunaBundle;
// Ling-3.2-air (kLing32): a model DIRECTORY (config.json model_type bailing_moe_v3_vl), text only. src/engine/ling32_engine.cpp.
struct Ling32Bundle;
// Raon-1 mini (kRaon1): the GGUF (general.architecture raon1), its one-card runtime, text only. src/engine/raon1_engine.cpp.
struct Raon1Bundle;
// Tencent Hy4-flash (kHy4Flash): a model DIRECTORY (hy4flash_ie.json), the two-card forward with 8-bit experts, the
// tokenizer.json tokenizer and the checkpoint's chat template. src/engine/hy4flash_engine.cpp.
struct Hy4FlashBundle;
struct Xing4Bundle;   // Xing4.0-29B-A4B (kXing4): src/engine/xing4_engine.cpp
// Inkling-Small (kInkling): the GGUF, the one-card runtime (InklingModel), the GGUF's tokenizer and its chat format.
// src/engine/inkling_engine.cpp (docs/inkling/00_PORT_PLAN.md P5).
struct InklingBundle;
// Inkling 2 Mini (kInkling2): a model DIRECTORY (config.json model_type inkling2_loop), the one-card runtime (Inkling2Model),
// the tokenizer.json tokenizer and the checkpoint's chat template. src/engine/inkling2_engine.cpp.
struct Inkling2Bundle;

// Pinned (USM host) staging buffer for the host-bounced logits row. Every
// multi-card / host-runtime path (DenseModelTP, qwen3next, qwen35 TP/split,
// deepseek4, glm5next, qwen4exp) lands the vocab row here and the engine queue
// copies it to d_logits_ once per token; with a pageable std::vector that H2D
// is a driver-staged copy. Bound to the engine allocator's context once at
// load (Engine::create); before bind(), or if the USM allocation fails, it
// degrades to pageable malloc so nothing else changes. Same resize/size/data
// surface as the vector it replaces; contents survive a growing resize.
class PinnedHalfBuf {
public:
    PinnedHalfBuf() = default;
    ~PinnedHalfBuf() { release(); }
    PinnedHalfBuf(const PinnedHalfBuf&) = delete;
    PinnedHalfBuf& operator=(const PinnedHalfBuf&) = delete;
    void bind(const sycl::context& c) { ctx_ = c; }
    void resize(size_t n) {
        if (n <= cap_) { n_ = n; return; }
        sycl::half* np = nullptr;
        bool np_pinned = false;
        if (ctx_) {
            np = static_cast<sycl::half*>(sycl::malloc_host(n * sizeof(sycl::half), *ctx_));
            np_pinned = (np != nullptr);
        }
        if (!np) np = static_cast<sycl::half*>(std::malloc(n * sizeof(sycl::half)));
        if (!np) throw std::bad_alloc();
        if (n_) std::memcpy(np, p_, n_ * sizeof(sycl::half));
        release();
        p_ = np; pinned_ = np_pinned; cap_ = n; n_ = n;
    }
    size_t            size()  const noexcept { return n_; }
    sycl::half*       data()        noexcept { return p_; }
    const sycl::half* data()  const noexcept { return p_; }
    sycl::half*       begin()       noexcept { return p_; }
    sycl::half*       end()         noexcept { return p_ + n_; }
    sycl::half&       operator[](size_t i)       noexcept { return p_[i]; }
    const sycl::half& operator[](size_t i) const noexcept { return p_[i]; }
    bool              pinned() const noexcept { return pinned_; }
private:
    void release() {
        if (!p_) return;
        if (pinned_) sycl::free(p_, *ctx_); else std::free(p_);
        p_ = nullptr; cap_ = n_ = 0; pinned_ = false;
    }
    std::optional<sycl::context> ctx_;
    sycl::half* p_   = nullptr;
    size_t      n_   = 0;
    size_t      cap_ = 0;
    bool        pinned_ = false;
};

// SamplingParams::max_tokens value meaning "no explicit cap": generate until
// EOS or the context budget. Safe because Engine::generate clamps with
// min(max_tokens, ctx_budget - prompt_tokens) after rejecting prompts that
// already exceed the budget.
inline constexpr uint32_t kMaxTokensUnlimited = UINT32_MAX;

struct VitalsWindow;   // ie/vitals.hpp

struct SamplingParams {
    // OpenAI tool_choice: "" / "auto", "none" (no call may start), "required" (the reply is a call), or a function name (a
    // call of that tool). Enforced by the tool-call guard where an arch has one (Xing4, DeepSeek-V4.1).
    std::string tool_choice;
    bool     tool_guard     = true;   // request "ie_tool_guard": false turns the guard off for this request (A/B on one load)
    std::string lane;                 // request "ie_lane": "main" = the harness's main conversation (Inkling 2's main lane: the
                                      // full-context lane on card 0 when --parallel > 1 on 2 cards); anything else = a sub-agent
    float    temperature    = 0.7f;
    uint32_t top_k          = 40;
    float    top_p          = 0.95f;
    float    min_p          = 0.0f;
    float    presence_penalty = 0.0f;
    float    frequency_penalty = 0.0f;
    float    repeat_penalty = 1.0f;   // 1.0 = off
    uint32_t repeat_window  = 64;     // clamped to 512 internally
    uint64_t seed           = 0;      // 0 = derive from steady_clock
    uint32_t max_tokens     = 512;
    bool     ignore_eos     = false;  // benchmarking: keep decoding exactly
                                      // max_tokens, never stop on eos/stop ids
                                      // (fixed-budget tg, == llama --ignore-eos).
    VitalsWindow* vitals    = nullptr;  // ie_vitals (docs/mimo26/IE_VITALS.md): a generator that supports it
                                        // (MiMo-V2.6) records per-token diagnostics here; never read back by it
};

// The largest --parallel (EngineOptions::parallel) the engine admits (P4 B14): each arch's own load-time check then refuses a
// lane count that does not fit, with the numbers. The 27B split path's forward_slots has the same cap (Qwen35SplitModel::kMaxSlots).
inline constexpr uint32_t kMaxParallel = 16;
static_assert(kLanesAutoMax == kMaxParallel, "the auto lane pick's cap (ie/lanes_auto.hpp) is --parallel's");
// Inkling 2 Mini only (its batch slots; with --gpus 2 a copy per card, N / 2 conversations each): --parallel up to this. The
// command line admits it for every model; Engine::load refuses above kMaxParallel for any other arch, as before.
inline constexpr uint32_t kMaxParallelInkling2 = 32;

struct EngineOptions {
    uint32_t max_ctx       = 8192;
    uint32_t cpu_threads   = 0; // 0 preserves the model CPU expert team default
    bool     int8_kv       = false;
    uint32_t prefill_chunk = 256;    // hard cap per docs/known_bugs.md
    bool     prefill_chunk_set = false;  // --prefill-chunk given: an arch with its own default (GLM) keeps this value
    uint32_t n_gpus        = 1;      // >1 → tensor-parallel split (dense archs only)
    uint32_t parallel      = 1;      // concurrent generations the engine admits (1-16).
                                     // >1 → generations run under the internal FIFO
                                     // gate; on the 27B split path decode is BATCHED
                                     // (joint-step scheduler over per-slot state
                                     // banks), other archs take whole-generation
                                     // FIFO turns. CLI: --parallel.
                                     // kLanesAuto (0, `ie serve`'s default since P4 B30):
                                     // the load picks N (ie/lanes_auto.hpp) and
                                     // parallel() reports the pick.
    uint32_t slot_ctx      = 0;      // per-slot ctx budget for the decode banks
                                     // (--parallel>1, split path). 0 = auto:
                                     // min(max_ctx, 65536). Each of the `parallel`
                                     // banks holds a full KV at this depth, so it
                                     // bounds VRAM; bank alloc failure is a clean
                                     // load-time refusal. CLI: --slot-ctx.
    bool     prompt_cache  = true;   // reuse cached prefix KV+DN across turns (crown
                                     // single-GPU + Qwen3-Next-80B fleet). Default-ON;
                                     // opt out via env IE_NO_PROMPT_CACHE=1 (or =false).
    bool     spec          = false;  // MTP self-speculative decode (Qwen3.6-27B
                                     // kQwen35Dense, GREEDY only; single/split/TP). Loads
                                     // the native MTP/NextN head (~0.6 GB) and runs
                                     // draft+verify; near-lossless vs plain greedy (rare
                                     // near-tie flips on the split, 2026-10-15). CLI: --spec.
    uint32_t spec_k        = 2;      // draft length. K=2 is the MEASURED optimum for the
                                     // 27B (verify cost grows ~linearly with K but accept
                                     // saturates): clean-box K=2 1.12× / K=3 1.06× / K=4
                                     // 0.98× (a LOSS). Same verify at all K. Override --spec-k.
    bool     spec_k_set    = false;  // 2026-10-21: --spec-k was given (the 27B's request lanes pick their own rows
                                     // per round when it was not: 3 on a Q8_0 file, 2 otherwise)
    std::string spec_head;           // gemma4 MTP draft head GGUF (separate file,
                                     // mtp-gemma-4-*-Q8_0.gguf). Empty → convention:
                                     // first mtp-*.gguf next to the target. CLI: --spec-head.
    std::string spec_draft;          // dspark separate-draft GGUF (kQwen35Dense target,
                                     // e.g. *-dspark-Q4_1.gguf). Loads a target-conditioned
                                     // DsparkDrafter; near-lossless GREEDY spec. CLI: --spec-draft.
    std::string mmproj;              // P4 B45: the vision projector GGUF (mmproj-*.gguf) for the
                                     // Qwen3.8 family (qwen4exp Flash-Next, the qwen35 27B split).
                                     // Given, the tower is loaded and placed on its card AT LOAD
                                     // (the card budget sees it). Empty: IE_MMPROJ, else
                                     // mmproj-F16.gguf / mmproj-BF16.gguf beside the model, found
                                     // and loaded at the first image (as before). CLI: --mmproj.
};

struct GenerateResult {
    std::string text;
    // deepseek4 (docs/deepseek4/72 Phase L): the completion parsed by the
    // model's own format — reasoning split off, tool calls as an OpenAI-format
    // JSON array ("" when none).  The Qwen ChatML path fills them too
    // (finish_chatml_reply: P4 B27's XML calls, P4 B35's reasoning).
    std::string reasoning_content;
    std::string tool_calls_json;
    // P4 B27: the byte offset in the decoded reply where the text generated AFTER
    // the model's first </think> begins (the decode's length up to and including
    // that token: P4 B35 shows the tag for the Qwen thinking templates, other
    // models' decode drops it); std::string::npos when the reply generated no
    // </think>. Set by the serial loops and the request lanes; only the ChatML
    // tool-call parse reads it (finish_chatml_reply), before the split moves the
    // reasoning out of `text`.
    size_t      answer_start      = std::string::npos;
    uint32_t    prompt_tokens     = 0;
    uint32_t    cached_tokens     = 0; // prompt tokens served from the prefix cache
    // 2026-11-21: the request lane that served it and that lane's context (positions; 0 = not a lanes reply). The server
    // reports them as usage.ie = {"lane", "ctx"} so a client can show each conversation's true limit.
    uint32_t    lane              = 0;
    uint32_t    lane_ctx          = 0;
    uint32_t    completion_tokens = 0;
    std::string finish_reason;        // "stop" | "length" | "abort"
    // deepseek41: a "length" reply cut off inside a tool call -- that call's name (docs/deepseek41/100).
    std::string truncated_tool_call;
    double      prefill_ms        = 0; // wall time of the prefill phase
    // deepseek41: what the prefill time was spent on. Without this the "tok/s" above
    // counts cached tokens as if they had been run and hides a fixed per-turn cost.
    double      restore_ms        = 0; // of prefill_ms: restoring the cached prefix
    double      early_decode_ms   = 0; // of decode_ms: the first `early_decode_n` tokens
    uint32_t    early_decode_n    = 0;
    std::string cache_source;          // "live" | "checkpoint" | "host slot" | "none" | "" (cache off)
    double      decode_ms         = 0; // wall time of the decode loop
};

// on_token receives each newly-decoded UTF-8-complete text fragment.
// Return false to abort generation (finish_reason="abort").
using TokenCallback = std::function<bool(std::string_view)>;

class Engine {
public:
    static std::unique_ptr<Engine> load(const std::string& gguf_path,
                                        const EngineOptions& opts,
                                        std::string& err);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const Tokenizer&  tokenizer() const noexcept { return tok_; }
    const std::string& memory_residency_json() const noexcept { return memory_residency_json_; }
    // Vision READINESS of this load (not the architecture's support, which `ie capabilities` reports): {"ready": bool,
    // "reason": "<why not, or empty>", "image_tokens": N (when the arch caps an image)} -- served at /props (P11).
    std::string vision_status_json() const;
    // Conversations the server keeps at once, counting the live one: 0 = no prefix reuse, 1 = only the live
    // conversation's KV is reused (a side request evicts it), more = host slots hold whole conversations (sized for
    // full-length ones; the memory floor can keep fewer). Arches not surveyed report 1. Served at /props as
    // "prompt_cache_slots"; clients decide whether side requests are cheap.
    uint32_t prompt_cache_slots() const;
    // P4 B4 (docs/mimo26/P4_B4_SERVE.md) and P4 B6b (docs/deepseek41/P4_B6B_SERVE.md): the lanes' serving state for /health --
    // {"lanes_active": N, "decoding": n, "tokens": committed ids, "step_ms": x, "rows_per_step": y, "turns", "paused_ms", then
    // MiMo-V2.6's "gate_ms_*" and "draft_*" (B4, B5) or DeepSeek-V4.1's "handovers"} on those two arches at --parallel > 1; "" for every
    // other arch and at --parallel 1 (/health unchanged). Dispatches to the loaded arch's own (engine.cpp).
    std::string serving_status_json() const;
    // Crown-arch (qwen35moe) config view; meaningless when arch() is dense.
    const QwenConfig& config()    const noexcept { return model_.config(); }
    ModelArch arch()    const noexcept { return arch_; }
    // A DeepSeek-V4.1 model directory (config.json names deepseek_v41)? Such a path loads without GGUF.
    static bool ds41_dir(const std::string& path);
    // A MiMo-V2.6 model directory (config.json model_type mimo_v2)?
    static bool mimo26_dir(const std::string& path);
    // A Hy4-flash engine directory (it holds hy4flash_ie.json)?
    static bool hy4flash_dir(const std::string& path);
    // An Inkling 2 Mini model directory (config.json model_type inkling2_loop)?
    static bool inkling2_dir(const std::string& path);
    // A Ling-3.2-air model directory (config.json model_type bailing_moe_v3_vl)?
    static bool ling32_dir(const std::string& path);
    // A Xing4 GGUF (general.architecture xing4_0)?
    static bool xing4_gguf(const std::string& path);
    uint32_t  max_ctx() const noexcept { return opts_.max_ctx; }
    uint32_t  parallel() const noexcept { return opts_.parallel; }
    // P4 B38: the positions each of the request lanes 1..N-1 holds (lane 0 holds max_ctx); 0 with one lane. /props reports
    // it as slot_ctx, so a client sizes a sub-agent to its lane, not to the lead's window.
    uint32_t  slot_ctx() const noexcept { return lane_ctx_; }
    uint32_t  vocab()   const noexcept {
        // deepseek4 first: its config is inside the opaque Ds4Bundle, so the
        // count is cached here at load (and none of the branches below apply).
        if (arch_ == ModelArch::kDeepSeek4)   return ds4_vocab_;
        if (arch_ == ModelArch::kQwen4Exp)    return q4e_vocab_;
        if (arch_ == ModelArch::kGlm5Next)    return glm5_vocab_;
        if (is_dense_arch(arch_))             return dcfg_.vocab;   // valid in both single-GPU + TP
        if (arch_ == ModelArch::kQwen35Dense)
            return qwen35_tp_    ? qwen35_tp_model_.config().dense.vocab
                 : qwen35_split_ ? qwen35_split_model_.config().dense.vocab
                                 : qwen35_.config().dense.vocab;
        if (arch_ == ModelArch::kQwen3Moe)    return q3moe_tp_    ? q3moe_tp_model_.config().dense.vocab
                                                 : q3moe_split_ ? q3moe_split_model_.config().dense.vocab
                                                                  : q3moe_.config().dense.vocab;
        if (arch_ == ModelArch::kGptOss)      return gptoss_tp_ ? gptoss_tp_model_.config().dense.vocab
                                                                : gptoss_.config().dense.vocab;
        if (arch_ == ModelArch::kQwen3Next)   return next_model_.config().hybrid.dense.vocab;
        if (arch_ == ModelArch::kGemma4)      return gemma_model_.config().vocab;
        if (qwen35moe_split_)                 return qwen35moe_split_model_.config().vocab;
        return model_.config().vocab;
    }

    // cache_prefix_len: token count of the STABLE conversation prefix (the prompt
    // without the trailing generation-prompt/think suffix). The prompt cache
    // snapshots its endpoint there so the NEXT turn — which shares that stable
    // prefix but diverges at the gen-prompt — restores it. 0 = snapshot at full
    // depth (exact-repeat reuse only; used by direct/non-chat callers).
    // reply_cache: also snapshot the state at the end of the reply, keyed by
    // prompt++reply, on the trie-backed prompt caches. Only chat() sets it, and
    // only for templates whose history render of an assistant turn equals the
    // generation prompt + content (otherwise the next turn's tokens diverge
    // right after the assistant header and the endpoint could never hit).
    GenerateResult generate(const std::string& prompt,
                            const SamplingParams& sp,
                            const TokenCallback& on_token = {},
                            uint32_t cache_prefix_len = 0,
                            bool reply_cache = false,
                            uint32_t shared_prefix_len = 0,
                            bool anchor = false);
    // P4 B15: shared_prefix_len = the conversation-independent prefix (the system prompt + tools, from the chat template;
    // chat() sets it when the prompt cache is on, it is >= IE_SHARED_PREFIX_MIN tokens and IE_SHARED_PREFIX != 0). The crown
    // split and Flash-Next split their prefill there (at --parallel 1 and on the lanes alike, so the two agree); the crown
    // snapshots it into its prompt cache and Flash-Next's lanes into their shared host store, restorable into any lane.
    // P4 B36: anchor = the prompt ends with a user query (chat() sets it), so cache_prefix_len is that query's end: the crown's
    // lanes keep their snapshot there through the cache's supersede (LanesRequest::anchor, IE_Q35MOE_ANCHOR).

    // `tools_json`: raw OpenAI `tools` array; empty = no tools (template
    // output byte-identical to the pre-tools behavior).
    GenerateResult chat(std::span<const ChatTurn> turns,
                        const SamplingParams& sp,
                        const TokenCallback& on_token = {},
                        bool enable_thinking = true,
                        std::string_view tools_json = {},
                        std::string_view reasoning_effort = {});
    // P4 B33: the server is stopping (a signal or POST /admin/shutdown). Terminal and non-blocking: every generation in flight
    // ends with "abort" as soon as it can, without waiting for queued device work -- on the request lanes (crown, 27B,
    // Flash-Next) at once: the lane pipe's steps that have not started are dropped and no new piece, turn or callback starts
    // (LanesServe::abort_all); on the crown split a running prefill step also ends at its next layer boundary
    // (Qwen35MoeSplitModel::request_abort), at --parallel 1 too, where the prefill loop then aborts after that chunk.
    // What already runs on a card finishes by itself; the engine's destructor waits for it before it frees. Returns the
    // device steps that were running (what the stop still waits for), for the server's "[ie] stopped in" line. Archs with
    // their own serving loops (DeepSeek-V4.1, MiMo-V2.6) keep stopping through the token callback.
    uint32_t abort_all();
    // P4 B35: chat() splits this model's reasoning off at its </think> (a Qwen thinking template, reasoning.hpp
    // chatml_think_split), which the decoded text shows: with thinking on, the reasoning comes back in
    // GenerateResult::reasoning_content, and the server streams it as reasoning_content (ChatmlThinkStream).
    bool chatml_thinking() const noexcept { return chatml_think_; }
    // Metadata-only admission validation; safe before sending HTTP/SSE headers.
    std::string reasoning_effort_error(std::string_view effort) const;
    // A string GGUF key's value ("" when absent, not a string, or for the directory-loaded DeepSeek-V4.1 / MiMo-V2.6):
    // what recommended_sampling keys its rows on (P4 B20: the chat template, general.name, the base model's repo).
    std::string gguf_string(std::string_view key) const;

private:
    Engine() = default;
    // --- Multi-slot gate (agent serving, Phase 1b). Every generation runs its
    // GPU work under this FIFO ticket lock; when contended, the 27B-split
    // decode/prefill loops yield it at slice boundaries (host-staged slot
    // stash), so up to EngineOptions::parallel requests interleave. With one
    // request in flight, acquire/release are uncontended and no yield fires —
    // behavior and cost identical to the pre-gate engine. ---
    struct Gate {
        std::mutex mu;
        std::condition_variable cv;
        uint64_t next = 0;        // next ticket to hand out
        uint64_t serving = 0;     // ticket currently allowed to run
        std::atomic<uint64_t> inflight{0};   // holders + waiters, lock-free read
        void acquire() {
            std::unique_lock<std::mutex> l(mu);
            const uint64_t my = next++;
            inflight.store(next - serving, std::memory_order_relaxed);
            cv.wait(l, [&] { return serving == my; });
        }
        void release() {
            {
                std::lock_guard<std::mutex> l(mu);
                ++serving;
                inflight.store(next - serving, std::memory_order_relaxed);
            }
            cv.notify_all();
        }
        // Approximate by design: read without the lock. A stale read costs at
        // worst one extra slice before yielding or one unneeded stash.
        bool contended() const {
            return inflight.load(std::memory_order_relaxed) > 1;
        }
    } gate_;
    std::atomic<bool> stopping_{false};   // P4 B33: abort_all() was called (generate's prefill loop aborts after its chunk)

    // --- Joint-step decode scheduler (decode-throughput campaign, Phase 2b).
    // Spawned when --parallel>1 on the 27B split path. Request threads prefill
    // exactly as before (exclusive gate, chunk-yield), take their first token
    // from the live prefill logits, bank_store their state, RELEASE their gate
    // ticket, and enroll here; the stepper then drives batched decode: one
    // gate hold per step, forward_slots over the enrolled group, per-slot
    // repeat-penalty + sampling on-device from the slot-logits rows, picks
    // published to per-slot outboxes. Cancellation = want_stop, honored at
    // step boundaries. ---
    // Effective split-path prompt-cache caps (recorded at init so the VRAM
    // prompt cache was configured).
    FleetPrefixCacheConfig split_cache_cfg_{};
    struct BatchStepper {
        struct Slot {
            bool     used = false;        // bank ownership (request lifetime)
            bool     running = false;     // enrolled in the step group
            bool     want_stop = false;   // request-side abort
            bool     finished = false;
            uint32_t pos = 0;             // position of the pending token
            int32_t  pending = 0;         // token to forward next step
            SamplingParams sp{};
            uint64_t rng = 0;
            uint32_t made = 0, budget = 0;
            std::vector<int32_t> hist;    // prompt ++ generated (repeat window)
            std::deque<int32_t>  outbox;  // picks for the request thread
            std::string finish_reason;
        };
        std::mutex              mu;
        std::condition_variable cv;       // shared: stepper + request threads
        std::vector<Slot>       slots;
        std::thread             th;
        bool                    shutdown = false;
        int32_t* d_pick   = nullptr;      // [parallel] on head_dev
        int32_t* d_recent = nullptr;      // [512] repeat window on head_dev
    } stepper_;
    void stepper_spawn_();
    void stepper_loop_();
    // P4 B48: true while generate()'s decode loop runs the 27B split through Qwen35SplitModel::spec_step.
    bool q27_spec_step_ = false;
    // P4 B57: in-place restart points of the live sequence on the 27B / 35B splits at one request lane (ie/dn_ladder.hpp).
    // ladder_epoch_ counts every time the live state was replaced under a running request (a yield's unstash): that
    // request then stops taking copies.
    // P4 B60: the prompt cache's room on a split model = the VRAM each card has free NOW (measured: weights, context,
    // lanes and the vision tower are allocated), less what is still to be allocated at the first request: the working
    // buffers (kWorkBytes) and the restart points' copies. No count of "full contexts"; the cache evicts its oldest
    // entries to stay inside the room and skips a snapshot that alone does not fit. IE_PROMPT_CACHE_VRAM_MIB sets it.
    template <class Model> void q_prompt_cache_room(Model& m, const char* tag) {
        if (!prompt_cache_on_) return;
        constexpr uint64_t kWorkBytes = uint64_t(2) << 30;
        uint64_t room = UINT64_MAX;
        for (uint32_t d = 0; d < m.n_devices(); ++d) {
            const sycl::device dv = m.fleet()->dev(d).device();
            if (!dv.has(sycl::aspect::ext_intel_free_memory)) { room = 0; break; }
            const uint64_t fr = dv.get_info<sycl::ext::intel::info::device::free_memory>();
            uint64_t later = kWorkBytes;
            if (m.dev_has_dn(d) && !opts_.int8_kv && m.n_lanes() <= 1 && !(std::getenv("IE_DN_LADDER") && *std::getenv("IE_DN_LADDER") == '0')) {
                const auto& dn = m.dn_state(d);
                later += 18ull * dn.config().n_layers_linear * (dn.state_elems_per_layer() * 4 + dn.conv_elems_per_layer() * 2);
            }
            room = std::min(room, fr > later ? fr - later : uint64_t(1));
        }
        if (const char* s = std::getenv("IE_PROMPT_CACHE_VRAM_MIB"))
            if (unsigned v = unsigned(std::atoi(s))) room = uint64_t(v) << 20;
        if (!room || room == UINT64_MAX) {
            std::fprintf(stderr, "[%s] prompt cache: the cards do not report free memory; its entries are bounded by count only\n", tag);
            return;
        }
        fleet_cache_.set_limits(fleet_cache_.config().max_entries, room);
        std::fprintf(stderr, "[%s] prompt cache: %.1f GB a card -- what the cards have free after the model, the context and the lanes, "
                             "less the first request's working buffers; the oldest saved prompts are dropped to stay inside it\n", tag, room / 1e9);
    }
    DnLadder ladder_;
    bool     ladder_tried_ = false;
    uint64_t ladder_epoch_ = 0;
    bool q4e_look_step_ = false;    // P4 B56: Flash-Next's decode steps go through Q4eBundle::look_step
    bool q35m_look_step_ = false;   // P4 B53: the 35B split's decode steps go through look_step (prompt-lookup drafts)
    bool dense_look_step_ = false;  // 2026-10-28 (serving campaign P2): the dense fleet class's decode steps go through look_step
    // The decode loop's sampler for the NEXT token (set before each forward_step), for drafts sampled with it:
    // IE_QWEN35_SPEC_DRAFT_SAMPLED=1 (off by default: measured no better than argmax drafts, engine.cpp).
    Qwen35SplitModel::SpecDraftSampling q27_draft_;
    bool q27_draft_on_ = false;
    // 2026-11-30: the tool-call guard's token texts at one request lane (Engine::generate; the lanes keep their own)
    std::vector<std::string> sguard_pieces_;
    std::once_flag sguard_once_;
    // Arch-tagged backend pair (no virtual interface yet — two backends):
    // model_ is engaged when arch_ == kQwen35Moe (crown path, unchanged);
    // dense_ when arch_ == kQwen3Dense (dn_ stays uninit — reset() no-ops).
    sycl::event forward_step(sycl::queue& q, const int32_t* ids, uint32_t T,
                             uint32_t pos) {
        // DeepSeek-V4-Flash. Out of line because the runtimes are opaque here;
        // same host-bounce contract as the fleet paths (host ids in, host logits
        // out) except the logits arrive fp32 and are narrowed on the way in.
        if (glm5_) return glm5_forward(q, ids, T, pos);
        if (q4e_) return q4e_forward(q, ids, T, pos);
        if (ds4_) return ds4_forward(q, ids, T, pos);
        if (tp_) {
            // Multi-GPU tensor-parallel (dense only). `ids` is a device pointer
            // (d_ids_+pos); DenseModelTP wants host ids and writes host logits.
            // reset_kv on the first step of a generate (pos==0). The summed logits
            // are copied into d_logits_ so the existing GPU sampler is unchanged.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (T == 1 && dense_look_step_) {   // 2026-10-28 (P2): a decode step through the model's lookup step
                if (auto m = tp_model_.look_step(tp_ids_host_[0], pos, tp_logits_host_.data()); !m.empty())
                    std::fprintf(stderr, "dense look step: %s\n", m.c_str());
            } else
            if (auto m = tp_model_.forward(tp_ids_host_.data(), T, pos,
                                           /*reset_kv=*/(pos == 0),
                                           tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "TP forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (next_) {
            // Qwen3-Next-80B layer-split fleet. Like the TP path: host ids in,
            // host logits out (model owns per-card KV/DeltaNet), bounced into
            // d_logits_ so the existing GPU sampler is unchanged.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (auto m = next_model_.forward(tp_ids_host_.data(), T, pos,
                                             /*reset_kv=*/(pos == 0),
                                             tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "qwen3next forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (qwen35_tp_) {
            // Qwen3.6-27B TENSOR-PARALLEL fleet (both cards on the same token).
            // Same host-bounce as the split path: host ids in, host logits out.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (auto m = qwen35_tp_model_.forward(tp_ids_host_.data(), T, pos,
                                                  /*reset_kv=*/(pos == 0),
                                                  tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "qwen35tp forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (qwen35_split_) {
            // Qwen3.6-27B layer-split fleet (same host-bounce as the next_ path):
            // host ids in, host logits out (model owns per-card KV/DeltaNet),
            // bounced into d_logits_ so the existing GPU sampler is unchanged.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (T == 1 && q27_spec_step_) {   // P4 B48: a decode step through the model's speculative step
                if (auto m = qwen35_split_model_.spec_step(tp_ids_host_[0], pos, tp_logits_host_.data(),
                                                           q27_draft_on_ ? &q27_draft_ : nullptr); !m.empty())
                    std::fprintf(stderr, "qwen35split spec step: %s\n", m.c_str());
            } else
            if (auto m = qwen35_split_model_.forward(tp_ids_host_.data(), T, pos,
                                                     /*reset_kv=*/(pos == 0),
                                                     tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "qwen35split forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (qwen35moe_split_) {
            // Crown (kQwen35Moe) all-Q8_0 layer-split fleet. Same host-bounce as the
            // 27B split path: host ids in, host logits out (model owns per-card
            // KV/DeltaNet), bounced into d_logits_ so the GPU sampler is unchanged.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (T == 1 && q35m_look_step_) {   // P4 B53: a decode step through the model's lookup step
                if (auto m = qwen35moe_split_model_.look_step(tp_ids_host_[0], pos, tp_logits_host_.data()); !m.empty())
                    std::fprintf(stderr, "qwen35moe_split look step: %s\n", m.c_str());
            } else
            if (auto m = qwen35moe_split_model_.forward(tp_ids_host_.data(), T, pos,
                                                        /*reset_kv=*/(pos == 0),
                                                        tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "qwen35moe_split forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (q3moe_split_) {
            // Qwen3 MoE (kQwen3Moe) layer-split fleet (Coder-30B / Tongyi). Same
            // host-bounce as the crown split: host ids in, host logits out (model
            // owns per-card KV), bounced into d_logits_ so the GPU sampler is unchanged.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (auto m = q3moe_split_model_.forward(tp_ids_host_.data(), T, pos,
                                                    /*reset_kv=*/(pos == 0),
                                                    tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "q3moe_split forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (q3moe_tp_) {
            // Qwen3 MoE (kQwen3Moe) TENSOR-PARALLEL fleet (Coder-30B / Tongyi):
            // head-sharded attention (both cards compute over half the heads + half
            // the KV) + expert-sharded MoE. Same host-bounce as the other TP paths.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (auto m = q3moe_tp_model_.forward(tp_ids_host_.data(), T, pos,
                                                 /*reset_kv=*/(pos == 0),
                                                 tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "q3moe_tp forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (gptoss_tp_) {
            // gpt-oss tensor-parallel fleet (MXFP4 experts sharded, attn replicated).
            // Same host-bounce as the other TP paths.
            if (tp_ids_host_.size() < T) tp_ids_host_.resize(T);
            alloc_.d2h(tp_ids_host_.data(), ids, T * sizeof(int32_t));   // pinned stage (issue #2)
            if (auto m = gptoss_tp_model_.forward(tp_ids_host_.data(), T, pos,
                                                  /*reset_kv=*/(pos == 0),
                                                  tp_logits_host_.data()); !m.empty())
                std::fprintf(stderr, "gptoss-tp forward: %s\n", m.c_str());
            return q.memcpy(d_logits_, tp_logits_host_.data(),
                            uint64_t(vocab()) * sizeof(sycl::half));
        }
        if (is_dense_arch(arch_))
            return dense_.forward(q, ids, T, pos, kv_, d_logits_);
        if (arch_ == ModelArch::kQwen35Dense)
            return qwen35_.forward(q, ids, T, pos, kv_, dn_, d_logits_);
        if (arch_ == ModelArch::kQwen3Moe)
            return q3moe_.forward(q, ids, T, pos, kv_, d_logits_);
        if (arch_ == ModelArch::kGptOss)
            return gptoss_.forward(q, ids, T, pos, kv_, d_logits_);
        if (arch_ == ModelArch::kGemma4)
            // Gemma self-manages per-layer KV (kv_ unused); writes device logits
            // directly. Each gen overwrites the cache from slot 0, and attention
            // reads only [0,pos], so no explicit reset is needed at pos==0.
            return gemma_model_.forward(q, ids, T, pos, kv_, d_logits_);
        return model_.forward(q, ids, T, pos, kv_, dn_, d_logits_);
    }
    // deepseek4 forward, defined in engine.cpp (Ds4Bundle is incomplete here).
    sycl::event ds4_forward(sycl::queue& q, const int32_t* ids, uint32_t T, uint32_t pos);
    // deepseek41 (src/engine/ds41_engine.cpp): the directory load and the chat/generate routes
    std::string    ds41_load(const std::string& dir);
    uint32_t ds41_prompt_cache_slots() const;
    uint32_t mimo26_prompt_cache_slots() const;
    std::string ds41_serving_status_json() const;     // serving_status_json on DeepSeek-V4.1 (src/engine/ds41_engine.cpp, P4 B6b)
    std::string mimo26_serving_status_json() const;   // serving_status_json on MiMo-V2.6 (src/engine/mimo26_engine.cpp, P4 B4)
    GenerateResult ds41_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                            bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult ds41_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // mimo26 (src/engine/mimo26_engine.cpp): the directory load and the chat/generate routes
    std::string    mimo26_load(const std::string& dir);
    GenerateResult mimo26_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                              bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult mimo26_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // hy4-flash (src/engine/hy4flash_engine.cpp): the directory load and the chat/generate routes
    std::string    hy4flash_load(const std::string& dir);
    GenerateResult hy4flash_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                                 bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult hy4flash_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // xing4 (src/engine/xing4_engine.cpp): the GGUF load and the chat/generate routes, on request lanes
    std::string    xing4_load(const std::string& path);
    GenerateResult xing4_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                              bool enable_thinking, std::string_view tools_json);
    GenerateResult xing4_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // laguna (src/engine/laguna_engine.cpp): the load (gguf_ already open) and the chat/generate routes
    std::string    laguna_load();
    GenerateResult laguna_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                               bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult laguna_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // inkling (src/engine/inkling_engine.cpp): the load (gguf_ already open) and the chat/generate routes
    std::string    inkling_load();
    GenerateResult inkling_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                                bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult inkling_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // inkling2 (src/engine/inkling2_engine.cpp): the directory load and the chat/generate routes
    std::string    inkling2_load(const std::string& dir);
    GenerateResult inkling2_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                                 bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult inkling2_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // ling32 (src/engine/ling32_engine.cpp): the directory load and the chat/generate routes
    std::string    ling32_load(const std::string& dir);
    GenerateResult ling32_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                               bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult ling32_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // raon1 (src/engine/raon1_engine.cpp): the load and the chat/generate routes
    std::string    raon1_load();
    GenerateResult raon1_chat(std::span<const ChatTurn> turns, const SamplingParams& sp, const TokenCallback& on_token,
                              bool enable_thinking, std::string_view tools_json, std::string_view reasoning_effort);
    GenerateResult raon1_generate(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token);
    // qwen4exp forward, defined in engine.cpp (Q4eBundle is incomplete here).
    sycl::event q4e_forward(sycl::queue& q, const int32_t* ids, uint32_t T, uint32_t pos);
    // P4 B8: Flash-Next at --parallel N > 1 on two cards -- the request on a lane of the shared lanes module (engine.cpp).
    struct QvisPendingImage;
    GenerateResult q4e_generate_lanes(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token,
                                      uint32_t cache_prefix_len, uint32_t shared_prefix_len = 0,
                                      std::vector<QvisPendingImage>* imgs = nullptr);   // (2026-10-23: images on the lanes)
    // P4 B10: the crown split at --parallel N > 1 -- the lanes module over the model's request lanes (engine.cpp).
    std::string    q35m_lanes_init();
    // P4 B18: the 27B split at --parallel N > 1 -- the lanes module over Qwen35SplitModel's request lanes (engine.cpp,
    // Q27LanesModel); requests run through q35m_generate_lanes (the same front half)
    std::string    q27_lanes_init();
    std::string    dense_lanes_init();   // the same for DenseModelTP (DenseLanesModel)
    // imgs (2026-10-21, the 27B's lanes only): the request's decoded images, encoded here against the prompt's pad runs
    // and staged on the request's lane (LanesRequest::vision); such a request stays out of the prompt cache.
    struct QvisPendingImage;
    GenerateResult q35m_generate_lanes(const std::string& prompt, const SamplingParams& sp, const TokenCallback& on_token,
                                       uint32_t cache_prefix_len, bool reply_cache, uint32_t shared_prefix_len = 0,
                                       bool anchor = false, std::vector<QvisPendingImage>* imgs = nullptr);
    sycl::event glm5_forward(sycl::queue& q, const int32_t* ids, uint32_t T, uint32_t pos);
    sycl::event glm5_logits(sycl::queue& q);
    sycl::event glm5_host_logits(sycl::queue& q);
    GgufReader      gguf_;
    DeviceAllocator alloc_;
    ModelArch       arch_ = ModelArch::kQwen35Moe;
    QwenModel       model_;
    DenseModel      dense_;
    Qwen35DenseModel qwen35_;
    Qwen3MoeModel   q3moe_;
    GptOssModel     gptoss_;          // gpt-oss (OpenAI MoE): sinks + alternating SWA + top-4 MXFP4 MoE
    Gemma4Model     gemma_model_;     // Gemma 4 (self-manages per-layer KV)
    DenseConfig     dcfg_;            // dense config (set at load; used by vocab() in both modes)
    KvCache         kv_;
    DeltaNetState   dn_;
    // Prompt/KV cache (crown kQwen35Moe single-GPU only; gated on opts_.prompt_cache).
    // Token-trie of (KV slab, DeltaNet snapshot) endpoints; lets generate() restore a
    // cached prefix instead of re-prefilling it. Inert unless prompt_cache_on_.
    PrefixCache     prefix_cache_;
    bool            prompt_cache_on_ = false;
    Tokenizer       tok_;
    EngineOptions   opts_;
    uint32_t        lane_ctx_ = 0;   // P4 B38: see slot_ctx()
    // Multi-GPU tensor-parallel path (dense archs, opts.n_gpus > 1). When tp_ is
    // set, the single-GPU dense_/kv_ are NOT loaded; tp_model_ owns the split
    // weights + per-card KV, and forward_step bounces logits into d_logits_.
    bool            tp_ = false;
    bool            next_ = false;        // Qwen3-Next-80B layer-split fleet path
    bool            qwen35_split_ = false;// Qwen3.6-27B (kQwen35Dense) layer-split fleet path
    bool            qwen35moe_split_ = false;// crown (kQwen35Moe) all-Q8_0 layer-split fleet path
    bool            q3moe_split_ = false;  // Qwen3 MoE (kQwen3Moe) layer-split fleet path
    bool            q3moe_tp_ = false;    // Qwen3 MoE (kQwen3Moe) TENSOR-PARALLEL path (head-shard attn + expert-shard MoE)
    bool            qwen35_tp_ = false;   // Qwen3.6-27B (kQwen35Dense) TENSOR-PARALLEL path
    bool            gptoss_tp_ = false;   // gpt-oss (kGptOss) MoE TENSOR-PARALLEL path
    bool            spec_ = false;        // MTP self-speculative decode (kQwen35Dense single-GPU)
    bool            spec_draft_ = false;  // dspark separate-draft spec decode (kQwen35Dense single-GPU)
    std::unique_ptr<DsparkDrafter> dspark_drafter_;  // loaded only with --spec-draft
    DeviceFleet     fleet_;
    DenseModelTP    tp_model_;
    Qwen3NextModel  next_model_;          // owns split weights + per-card KV/DeltaNet
    Qwen35SplitModel qwen35_split_model_; // 27B layer-split: per-card weights + KV/DeltaNet
    Qwen35MoeSplitModel qwen35moe_split_model_; // crown all-Q8_0 layer-split: per-card MoE + KV/DeltaNet
    Qwen3MoeSplitModel q3moe_split_model_;      // qwen3moe layer-split: per-card Q4_K/Q6_K MoE + full-attn KV
    Qwen3MoeTpModel q3moe_tp_model_;            // qwen3moe tensor-parallel: head-shard attn (halved KV) + expert-shard MoE
    Qwen35TpModel   qwen35_tp_model_;     // 27B tensor-parallel: per-card sharded FFN + KV/DeltaNet
    GptOssTpModel   gptoss_tp_model_;     // gpt-oss MoE tensor-parallel: per-card sharded MXFP4 experts + KV
    // 80B fleet prompt/KV cache (kQwen3Next; gated on prompt_cache_on_). Per-endpoint
    // vector<KvCache>+vector<DeltaNetState> snapshots, one per card — the crown design
    // run once per device. Declared AFTER next_model_/fleet_ so it destructs FIRST,
    // freeing its per-card snapshots while the fleet allocators are still alive.
    FleetPrefixCache fleet_cache_;
    // P4 B10: the crown split's request lanes (--parallel N > 1). Declared after the model and fleet_cache_ so it destructs
    // FIRST: its pipe and serial worker stop before the state they drive goes.
    std::unique_ptr<Q35mLanes> q35m_;
    // P4 B18: the 27B split's request lanes (--parallel N > 1 unless IE_QWEN35_LANES=0 / --spec / --int8-kv); the same ordering
    // rule as q35m_. q27_share_: on unless IE_QWEN35_SHARED_PREFIX=0 (the shared-prefix split and snapshot on the piece grid,
    // --parallel 1 AND the lanes; P4 B25).
    std::unique_ptr<Q35mLanes> q27_;
    bool q27_share_ = false;
    // A one-card dense model's request lanes (IE_DENSE_LANES=1); after tp_model_, the same ordering rule.
    std::unique_ptr<Q35mLanes> dense_lanes_;
    // DeepSeek-V4-Flash. Owns the bound model (which points into gguf_'s mmap),
    // the per-card runtimes, their pinned host arena and their VRAM expert cache.
    // Declared HERE, after every fleet member and long after gguf_, so it
    // destructs before them — releasing the cards' memory while the reader whose
    // mmap its tensors point at is still alive.
    std::unique_ptr<Ds4Bundle> ds4_;
    std::unique_ptr<Ds41Bundle> ds41_;   // deepseek41 only; frees its runtime in its own destructor
    std::unique_ptr<Mimo26Bundle> mimo26_;   // mimo_v2 only; frees its runtime in its own destructor
    std::unique_ptr<Hy4FlashBundle> hy4f_;   // hy4-flash only; frees its runtime in its own destructor
    std::mutex hy4f_mu_;                     // one request at a time on the one runtime
    std::unique_ptr<Xing4Bundle> xg4_;       // xing4 only (its lanes server inside)
    std::unique_ptr<LagunaBundle> laguna_;   // laguna only; reads gguf_'s mapping, so it is declared after gguf_
    std::mutex laguna_mu_;                   // one request at a time on the one runtime
    std::unique_ptr<InklingBundle> inkling_; // inkling only; reads gguf_'s mapping, so it is declared after gguf_
    std::mutex inkling_mu_;
    std::unique_ptr<Inkling2Bundle> inkling2_;   // inkling2 only; frees its runtime in its own destructor
    std::mutex inkling2_mu_;                     // one request at a time on the one runtime
    std::unique_ptr<Ling32Bundle> ling32_;       // ling32 only
    std::mutex ling32_mu_;                       // one request at a time on the one runtime
    std::unique_ptr<Raon1Bundle> raon1_;         // raon1 only
    std::mutex raon1_mu_;                        // one request at a time on the one runtime
    uint32_t        ds4_vocab_ = 0;       // cached: vocab() cannot see into Ds4Bundle
    // DeepSeek-V4-Flash-Vision-Exp (docs/deepseek4/70_VISION_EXP_PORT_PLAN.md P3/P4).
    // load() finds the vision sidecar beside the GGUF and uploads the tower on
    // GPU 0 BEFORE the runtime plans its expert arena; chat() decodes each image
    // (official resize/pad) and prepends one placeholder token per image;
    // generate() expands every placeholder into its N-layout block (CPU), then
    // encodes the images under the GPU gate and stages the rows + spans here;
    // ds4_forward applies them right after its pos==0 reset. Declared AFTER
    // alloc_: the tower frees pinned host memory on alloc_'s queue.
    std::unique_ptr<Ds4Vision> ds4_vis_;
    std::string     ds4_vis_path_;        // resolved sidecar ("" = text-only file)
    struct Ds4PendingImage {
        std::vector<float>   px;          // [3, H, W] normalised
        uint32_t             H = 0, W = 0;
        Ds4VisGeom           geom;
        std::vector<int32_t> types, perm; // block layout, set by ds4_expand_vision
    };
    std::vector<Ds4PendingImage> ds4_pending_imgs_;
    struct Ds4VisSpan { uint32_t t0, n, start_off; };
    std::vector<Ds4VisSpan> ds4_vis_spans_;
    std::vector<float>      ds4_vis_rows_;     // concat block rows, span order
    bool                    ds4_vis_active_ = false;
    std::string ds4_expand_vision(std::vector<int32_t>& ids);   // placeholders -> blocks (CPU)
    std::string ds4_stage_vision();                             // encode + assemble rows (GPU)
    void        ds4_apply_vision();
    // Qwen3.8-Flash-Next bundle (same destruction-order rationale as ds4_).
    std::string memory_residency_json_ = "null";
    std::unique_ptr<Glm5Bundle> glm5_; // destroyed before allocators and GGUF mmap
    uint32_t glm5_vocab_ = 0;
    std::string glm5_err_;
    std::unique_ptr<Q4eBundle> q4e_;
    uint32_t        q4e_vocab_ = 0;
    std::string     q4e_err_;             // forward-failure latch (mirrors ds4_err_)
    // Vision for the Qwen3.8 family on one tower class (Qwen4Vision): Flash-Next
    // (kQwen4Exp, docs/qwen4/16_vision_port.md §4) and, P4 B45, the 27B two-card
    // split (kQwen35Dense + qwen35_split_; ~/ds41_work/p60/vision-splits/STUDY.md
    // step 1). chat() decodes each image and rewrites the turn's content with the
    // pad run; generate() encodes the pending images on the model's vision card
    // and stages the splice rows + M-RoPE table here; qvis_apply hands them to
    // the model (q4e_forward: right AFTER its pos==0 reset, which would otherwise
    // wipe them; the 27B split: once before its prefill, its staging survives
    // resets and is cleared at every generate()). Staging clears at the next
    // generate(). Engine-global, so images need --parallel 1 here; the 27B split's request lanes encode each request's
    // images into the request (qvis_encode) and stage them on its lane instead.
    std::unique_ptr<Qwen4Vision> qvis_tower_;
    std::string     model_path_;          // gguf path from load() (mmproj discovery)
    std::string     qvis_mmproj_;         // resolved mmproj path ("" = none found yet)
    struct QvisPendingImage { std::vector<float> px; uint32_t H, W; };
    std::vector<QvisPendingImage> qvis_pending_;
    std::vector<float>   qvis_rows_;      // concat merged rows, span order
    std::vector<std::pair<uint32_t, uint32_t>> qvis_spans_;  // (t0, n)
    std::vector<uint64_t> qvis_hash_;                        // P4 B62: per span, the image's hash (the restart points' key)
    std::vector<int32_t> qvis_pos3_;      // [3, n_prompt]
    int32_t              qvis_delta_ = 0;
    bool                 qvis_active_ = false;
    // (engine.cpp) The mmproj path: opts_.mmproj, else IE_MMPROJ, else mmproj-F16.gguf /
    // mmproj-BF16.gguf beside the model or one directory up ("" = none); the vision
    // card's allocator (Flash-Next: the tail stage's; the 27B split: the head card's);
    // load the tower's weights (CPU f32) and check its mm.2 width against the model's
    // hidden size; upload them to the vision card. --mmproj runs load + upload at
    // Engine::load (the 27B's card budget counts them); otherwise the first image does.
    std::string      qvis_resolve_mmproj();
    DeviceAllocator* qvis_alloc();
    std::string      qvis_load_tower();
    std::string      qvis_upload_tower();
    // Encode the pending images against the tokenized prompt and fill the staging
    // above; apply the staging to the loaded model ("" or the first error).
    std::string qvis_stage(const std::vector<int32_t>& ids);
    std::string qvis_apply();
    // qvis_stage's encode into caller-owned parts (rows in span order, (t0, n) spans, per-image hashes, the [3, n] M-RoPE
    // table and delta); the tower runs under qvis_mu_ (one encode scratch: the lanes' requests encode on their own threads)
    std::string qvis_encode(const std::vector<int32_t>& ids, std::vector<QvisPendingImage>& imgs, std::vector<float>& rows,
                            std::vector<std::pair<uint32_t, uint32_t>>& spans, std::vector<uint64_t>& hash,
                            std::vector<int32_t>& pos3, int32_t& delta);
    std::mutex  qvis_mu_;
    // Deepest prefix the deepseek4 prompt cache will snapshot. Capped at load
    // because the snapshot (22.55 MiB + 6.88 kB/token PER CARD at the default fp16 values) is drawn from
    // the same reserve the expert arena is derived from, and trading expert
    // residency for cached prefix is a decode-throughput loss. See the load site.
    uint32_t        ds4_cache_max_prefix_ = 0;
    // Last deepseek4 forward error. forward_step cannot return one (it returns a
    // sycl::event), and continuing past a failed forward would sample stale
    // logits into text that LOOKS like output — so the failure is latched here
    // and generate() stops on it. Cleared at the top of every generate().
    std::string     ds4_err_;
    std::vector<int32_t>    tp_ids_host_;
    PinnedHalfBuf           tp_logits_host_;   // pinned; bound in Engine::create
    sycl::half*     d_logits_ = nullptr;
    int32_t*        d_ids_    = nullptr;
    int32_t*        d_pick_   = nullptr;
    int32_t*        d_recent_ = nullptr;
    // Per-arch generation stop tokens (besides eos): qwen → {<|im_end|>, -1};
    // llama → {<|eot_id|>, <|end_of_text|>}. Set at load.
    int32_t         stop_ids_[2] = {-1, -1};
    // <tool_call>/</tool_call> ids: preserved through skip-special decode so
    // text-embedded tool calls survive into the OpenAI response content.
    int32_t         tool_call_ids_[2] = {-1, -1};
    // P4 B27: </think> (-1 when the vocab has none); GenerateResult::answer_start.
    int32_t         think_close_id_ = -1;
    size_t          reply_answer_start(std::span<const int32_t> generated) const;
    bool            chatml_think_ = false;   // P4 B35: chatml_thinking(); set at load, with tok_.show_special(</think>)
};

size_t utf8_complete_prefix_len(std::string_view s);

// P4 B27 / B28 / B35: Engine::chat's ChatML reply after generate() (host-only: tests/unit/chatml_xml_tools_test).
// `xml_tools`: the template teaches the XML tool form (ChatmlXmlTools::enabled); with tools given and a <tool_call> in
// the text, the calls are parsed out -- with `think_open` (the generation prompt opened <think>) only the text from
// r.answer_start on (B27), or, for a reply with no </think> that ended on its own, the calls that end it (B28);
// thinking off: the whole reply. `think_split` (thinking on with a template chatml_think_split names): then the
// reasoning moves to r.reasoning_content and r.text keeps the answer (split_chatml_think, after the calls are out).
void finish_chatml_reply(GenerateResult& r, std::string_view tools_json, bool xml_tools, bool think_open, bool think_split);

}  // namespace ie
