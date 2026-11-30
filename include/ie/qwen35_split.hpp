// include/ie/qwen35_split.hpp — Qwen3.6-27B (`kQwen35Dense`) multi-GPU LAYER-SPLIT.
//
// ADDITIVE companion to the validated single-GPU `Qwen35DenseModel` (qwen35_dense.
// {hpp,cpp}, PPL 5.34) — that file is NEVER edited. This mirrors the proven 80B
// fleet scaffold (`Qwen3NextModel`, qwen3next.{hpp,cpp}): the SAME hybrid family
// (gated-DeltaNet linear layers + gated full-attn layers) MINUS the MoE — the FFN
// is a plain dense SwiGLU. Per layer L → plan.dev_of_layer[L]'s card; embed →
// plan.embed_dev, lm_head → plan.head_dev. Device-by-device forward with ONE
// residual hand-off per card boundary, host-logits bounce (mirroring the TP /
// next_ engine paths). `--gpus 1` keeps using `Qwen35DenseModel`; `--gpus N` uses
// this. Per-layer math is lifted VERBATIM from qwen35_dense.cpp's forward — only
// the orchestration becomes per-card.
//
// 27B DeltaNet conventions (vs the 80B's): SEPARATE ssm_alpha/ssm_beta projections
// (N-padded to 64 → batched gemm + extract_cols), TILE repeat 16→48 (interleave
// =false), n_v_heads=48, conv_channels=10240, ssm_inner=6144. NOT the 80B's fused
// ssm_ba / interleave repeat / MoE.
//
// Design: docs/superpowers/specs/2026-06-20-qwen35-27b-multigpu-split.md.
#pragma once

#include "ie/allocator.hpp"          // DeviceFleet, DeviceAllocator
#include "ie/dense_split.hpp"        // LayerPlan (reused as-is)
#include "ie/dense_transformer.hpp"  // DenseQuantPtr, dense::upload*
#include "ie/deltanet_state.hpp"     // DeltaNetState
#include "ie/ngram_draft.hpp"         // Ds41NgramIndex (P4 B52 lookup drafts)
#include "ie/prefill_gemm.hpp"
#include "ie/gguf.hpp"
#include "ie/kv_cache.hpp"
#include "ie/lanes_auto.hpp"         // LanesAutoFit (P4 B30)
#include "ie/model_config.hpp"       // Qwen35Config
#include "ie/qwen35_dense.hpp"       // MtpHead + Qwen35SpecCheckpoint (spec-decode)
#include "ie/qwen4_vision.hpp"       // Qwen4VisSpan + the mrope slice / splice ranges (P4 B45 vision)

#include <atomic>
#include <condition_variable>
#include <functional>
#include <thread>
#include <span>

#include <sycl/sycl.hpp>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace ie {

class Qwen35SplitModel {
public:
    Qwen35SplitModel() = default;
    ~Qwen35SplitModel();
    Qwen35SplitModel(const Qwen35SplitModel&) = delete;
    Qwen35SplitModel& operator=(const Qwen35SplitModel&) = delete;

    // Load every weight onto plan.dev_of_layer[L]'s card; embed → plan.embed_dev,
    // lm_head → plan.head_dev. Per-card hybrid caches sized to that card's layer
    // mix. `fleet` and `g` must outlive this object. "" on success, else error.
    // max_ctx sizes each card's KvCache (Engine passes opts.max_ctx).
    std::string load(DeviceFleet& fleet, const LayerPlan& plan,
                     const GgufReader& g, const Qwen35Config& cfg,
                     uint32_t max_ctx = 2048, bool int8_kv = false);

    const Qwen35Config& config() const noexcept { return cfg_; }

    // ---- 2026-11-21: TENSOR PARALLEL on two cards (IE_QWEN35_TP=1). Set before load(). Every layer runs on BOTH cards,
    // each holding exactly half of every projection: full attention 12 of the 24 query heads and 2 of the 4 KV heads (the
    // output projection split by its input), DeltaNet 8 of the 16 key heads and the 24 value heads that tile them (conv,
    // state, gate, alpha/beta, A and dt by head; the output projection split by its input), the FFN gate/up by output and
    // down by input. Two sums per layer (the attention/DeltaNet block and the FFN), pushed card to card (one shared
    // context with peer access: push only, peer reads are not used) and ordered on the cards by events, never by the host.
    // Each card reads half the weights per token and both work at once (the layer split runs them one after the other).
    // The lanes, the prompt cache, the MTP rounds and the restart points are this model's own: to the lanes the pair is ONE
    // stage (n_stages() == 1) whose step drives both cards. The embedding and the head stay on card 0.
    void set_tensor_parallel(bool on) noexcept { tp_ = on; }
    bool tensor_parallel() const noexcept { return tp_; }
    uint32_t n_stages() const noexcept { return tp_ ? 1u : n_dev_; }

    // Per-card state accessors for the multi-GPU FleetPrefixCache (prompt/KV cache).
    // 27B is a DeltaNet+full-attn hybrid (dense FFN), so it snapshots BOTH per-card
    // KvCache and DeltaNetState — identical surface to Qwen3NextModel/crown-split.
    // With request lanes (P4 B18, below) they are the SELECTED lane's state on that card.
    DeviceFleet*    fleet()                     const noexcept { return fleet_; }
    KvCache&        kv_cache(uint32_t dev)                     { return kv_at(dev); }
    DeltaNetState&  dn_state(uint32_t dev)                     { return dn_at(dev); }
    bool            dev_has_kv(uint32_t dev)    const          { return kv_[dev].ready(); }
    bool            dev_has_dn(uint32_t dev)    const          { return dn_[dev].ready(); }
    std::vector<uint64_t> device_bytes() const { return dev_bytes_; }

    // --- Batched multi-sequence decode (decode-throughput campaign, Phase 2a).
    // A slot bank holds a full per-card (KvCache @ slot_ctx, DeltaNetState)
    // pair. Prefill runs on the live kv_/dn_ singletons exactly as today; a
    // finished prefill is bank_store()d device-to-device, and forward_slots()
    // then reads/writes slot state IN the banks (the live state is untouched).
    std::string alloc_slot_banks(uint32_t n_slots, uint32_t slot_ctx);
    void        free_slot_banks();
    uint32_t    n_slot_banks() const noexcept { return n_banks_; }
    uint32_t    slot_ctx()     const noexcept { return slot_ctx_; }
    std::string bank_store(uint32_t slot, uint32_t depth);   // live → bank[slot]
    std::string bank_load(uint32_t slot, uint32_t depth);    // bank[slot] → live
    KvCache&       bank_kv(uint32_t slot, uint32_t dev) { return bank_kv_[slot][dev]; }
    DeltaNetState& bank_dn(uint32_t slot, uint32_t dev) { return bank_dn_[slot][dev]; }
    // Serving-stepper hooks: device slot-logits rows ([n_banks, vocab] fp16 on
    // head_dev) for on-device per-slot sampling, and the head device index.
    sycl::half* slot_logits_dev() const noexcept { return d_slot_logits_; }
    uint32_t    head_dev()        const noexcept { return plan_.head_dev; }
    // the STAGE that ends in the head: tensor parallel is one stage (0) driving both cards, its head on card head_dev()
    uint32_t    head_stage()      const noexcept { return tp_ ? 0u : plan_.head_dev; }
    // every layer's large projections are Q8_0 (a row group of any size then has the matrix-engine route: s8_rows)
    bool        rows_all_q8() const;

    // One decode step for N active slots: ids[i] is slot i's pending token at
    // sequence position positions[i] (arbitrary, per slot); slot state is read
    // and advanced in bank[slots[i]]. Per-slot logits land at
    // out_logits_host + i*vocab (fp16). Weight GEMMs are row-batched across
    // slots (the spec-verify batched kernels); attention, causal conv, and the
    // DeltaNet recurrence run per slot against bank state. N <= kMaxSlots (the
    // batched int-dot leaves take 2..16 rows).
    static constexpr uint32_t kMaxSlots = 16;
    std::string forward_slots(uint32_t N, const int32_t* ids,
                              const uint32_t* positions, const uint32_t* slots,
                              sycl::half* out_logits_host);

    // ---- P4 B18 (docs/lanes/LANES_SERVE.md): request lanes for `ie serve --parallel N` on the two-card split (the shared lanes
    // module; replaces the slot banks + BatchStepper unless IE_QWEN35_LANES=0). A lane is one sequence's KV + DeltaNet state on
    // every card; lane 0 is the state load() allocated at --ctx (nothing changes with one lane). init_lanes sizes every card's
    // workspace for max(max_rows, kMaxRows), then allocates lanes 1..n-1 at lane_ctx positions: refused, with the numbers, when a
    // card would keep less than reserve_bytes free after them (q35m_lanes_fit). Refuses --int8-kv (the rows path is fp16 KV).
    // P4 B30: with `fit` (auto; n_lanes is then kLanesAuto and unused) it picks n (lanes_auto_fit, up to fit->n_max) from what
    // each card has free, keeping fit->keep more; fit gets the cards' numbers and the pick (1 = no lanes allocated).
    std::string init_lanes(uint32_t n_lanes, uint32_t lane_ctx, uint32_t max_rows, uint64_t reserve_bytes,
                           LanesAutoFit* fit = nullptr);
    uint32_t    n_lanes() const noexcept { return 1u + uint32_t(lane_kv_.size()); }
    uint32_t    lane_ctx(uint32_t lane) const noexcept { return lane ? lane_ctx_ : max_ctx_; }
    uint64_t    lane_bytes(uint32_t dev) const noexcept { return dev < lane_bytes_.size() ? lane_bytes_[dev] : 0; }
    void        select_lane(uint32_t lane);   // every card: kv_cache/dn_state and the prefill stage act on the lane
    void        reset_state();                // the selected lane on every card: a new sequence
    // One card's part of one step of `lane` (a card-pipe stage). Card 0: embeds ids, runs its layers, copies the residual rows
    // [T, hidden] fp16 out to x_host. Card 1: copies them in, runs its layers and the head: the LAST row's logits land in
    // logits() (device, card 1). pos0 0 resets the lane on the card first. The layers are --parallel 1's for that piece:
    // T > 1 or pk = forward_pipelined's prefill walk (stage_card_prefill; forward()'s T > 1 walk is the same launches),
    // T == 1 and !pk = forward_slots' one-row decode walk (bit-identical to forward(T = 1): the Phase 2a certification).
    // Touches only that card's objects, so the two cards' stages may run at once on two threads.
    std::string forward_stage(uint32_t dev, uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0, sycl::half* x_host,
                              bool pk = false);
    sycl::half* logits() const noexcept { return lane_logits_; }
    // One card's part of ONE decode step of G = 2..kMaxRows lanes at once (a rows-mode group of the card pipe), one row per lane,
    // lane i at pos0[i] (never 0). forward_slots' walk with the rows' state addressed by lane (never through cur_): every
    // weight read once for the G rows; conv, recurrence, alpha/beta and attention per row. Card 1 leaves row i's logits at
    // rows_logits() + i * vocab.
    static constexpr uint32_t kMaxRows = 16;
    std::string forward_stage_rows(uint32_t dev, std::span<const uint32_t> lanes, const int32_t* ids, const uint32_t* pos0,
                                   sycl::half* x_host);
    // "" = the rows path's batched int-dot covers every projection (each dense weight and the head Q8_0-SoA, alpha/beta F16);
    // else why not (the lanes then step one lane at a time).
    std::string rows_off_reason() const;
    sycl::half* rows_logits() const noexcept { return rows_logits_; }

private:
    // Per-card layer walk for one group of slots (pure enqueue; used by
    // forward_slots' 2-card group pipeline and its serial fallback).
    std::string stage_card_slots(uint32_t dev, uint32_t T,
                                 const uint32_t* positions,
                                 const uint32_t* slots);
    // P4 B18: stage_card_slots' walk over any rows' state (row i: kv[i] / dn[i] on this card; kv[i]'s max_ctx is its KV
    // layout), its projections through sgemv_rows (forward_slots' forced batched int-dot route without the model-wide flag,
    // so a prefill piece on the other card keeps its own route). stage_card_slots is this walk over the banks.
    std::string stage_card_rows(uint32_t dev, uint32_t T, const uint32_t* positions, KvCache* const* kv, DeltaNetState* const* dn);
public:
    uint32_t n_devices() const noexcept { return n_dev_; }

    // Device-by-device forward. Host ids in, last token's logits to host fp16
    // (size vocab). reset_kv clears per-card hybrid state for a fresh sequence.
    // Spec-decode hooks (all optional; buffers live on plan.head_dev's card):
    //   all_logits_dev      — [T, vocab] lm_head over EVERY row (verify).
    //   hidden_pre_norm_dev — [T, hidden] final residual BEFORE output_norm.
    //   ckpts               — per-card DeltaNet checkpoints (size n_devices());
    //                         when set (and each ckpt.K >= T), the DeltaNet conv +
    //                         recurrence decompose into T single-token steps with
    //                         per-position state snapshots (byte-identical output).
    std::string forward(const int32_t* input_ids, uint32_t T, uint32_t start_pos,
                        bool reset_kv, sycl::half* out_logits_host,
                        sycl::half* all_logits_dev = nullptr,
                        sycl::half* hidden_pre_norm_dev = nullptr,
                        std::vector<Qwen35SpecCheckpoint>* ckpts = nullptr);

    // ---- MTP self-speculative GREEDY decode (--spec) on the split path ----
    // Same draft→verify→accept→commit machinery as the single-GPU
    // Qwen35DenseModel::spec_generate, with per-card KV/DeltaNet bookkeeping.
    // Near-lossless, not bit-exact: the verify forward's rounding can flip a
    // rare near-tie token vs plain greedy (measured 2026-10-15).
    // The NextN head lives on plan.head_dev (+~0.6 GB there, spec-only).
    using SpecEmit = std::function<bool(int32_t)>;
    std::string load_mtp_head(const GgufReader& g, uint32_t max_ctx);
    bool mtp_loaded() const noexcept { return mtp_.loaded; }

    // ---- P4 B48: speculation as a STEP of a normal decode loop -----------------------------------------------------
    // The caller keeps its own loop and samples every token itself (any sampler, penalties, stops, its prompt cache);
    // spec_step(token, pos) returns the logits of position `pos` for the input `token`, as forward(T = 1) would. Behind
    // it: the MTP head drafts V - 1 tokens and ONE forward verifies [token, drafts] (the weights read once for V rows);
    // while the caller's next sampled token equals the next draft, the next call is answered from the verified rows
    // without a forward. A sampled token that differs rolls the unused rows back (the DeltaNet checkpoints, the KV
    // lengths) and starts a new round. Every returned row is the model's own logits for that prefix, so the caller's
    // tokens are those of plain decode with the same sampler and seed.
    //   spec_step_init(K)   K = total verify rows (one input + K-1 drafts, 2..16); allocates once.
    // With implicit K only, IE_QWEN35_SERIAL_ROUND_ADAPT=1 opts into 2..6 rows for normal MTP rounds.
    //   spec_step_reset()   a new generation, or the model's state was restored / replaced: no pending rows, no hidden.
    //   spec_step_flush()   leave the model's state at the caller's position (before a stash, a snapshot, the end).
    std::string spec_step_init(uint32_t K, bool implicit_k = false);
    // P4 B52: prompt-lookup drafts. The step keeps the token history (the prompt handed here, then every token it is
    // given); when the last tokens repeat an earlier span of at least IE_QWEN35_LOOKUP_MIN tokens (default 8), the
    // draft is what followed that span -- up to kLookRows - 1 tokens, verified in one forward -- instead of the MTP
    // head's K - 1. Agent replies copy a lot (file contents, tool output, code being edited): a copied span costs one
    // forward per kLookRows tokens. Verified like any draft, so the tokens stay plain decoding's.
    // IE_QWEN35_LOOKUP=0 turns it off.
    void spec_step_context(const int32_t* ids, uint32_t n);
    static constexpr uint32_t kLookRows = 8;
    static constexpr uint32_t kLookBlock = 24;
    static constexpr uint32_t kLookStrong = 24;
    void        spec_step_reset();
    // The caller's sampler for the token AFTER `token` (seed = the seed it will use for that sample; the drafts take
    // seed, seed + 1, ..): the drafts are then sampled the way their targets will be. Null = argmax drafts.
    struct SpecDraftSampling { float temperature = 0.f; uint32_t top_k = 0; float top_p = 1.f, min_p = 0.f; uint64_t seed = 0; };
    std::string spec_step(int32_t token, uint32_t pos, sycl::half* logits_host, const SpecDraftSampling* ds = nullptr);
    std::string spec_step_flush();
    // Self-contained: resets per-card state, chunk-prefills ids[0..P0) (exporting
    // the conditioning hidden), then runs the draft/verify loop. Emits committed
    // tokens in order via `emit` (return false to stop). Greedy/argmax only.
    std::string spec_generate(const int32_t* ids, uint32_t P0, uint32_t pf_chunk,
                              uint32_t max_new, uint32_t K, const SpecEmit& emit,
                              double* prefill_ms_out);

    // ---- PIPELINED PREFILL (2 cards): card 1 computes chunk c while card 0 ----
    // runs chunk c+1 — the layer-split's idle-card tax removed for prefill.
    // Falls back to the serial per-chunk path unless (n_dev==2, embed on dev 0,
    // head on dev 1, T_total > chunk). Same math per chunk as forward(); logits
    // of the LAST token → out_logits_host. Gated at the engine by IE_QWEN35_PIPELINE.
    std::string forward_pipelined(const int32_t* ids, uint32_t T_total,
                                  uint32_t start_pos, bool reset_kv, uint32_t chunk,
                                  sycl::half* out_logits_host,
                                  sycl::half* hidden_last_dev = nullptr);

    // ---- P4 B45: IMAGE INPUT on the --parallel 1 paths (forward / forward_pipelined; ~/ds41_work/p60/vision-splits/
    // STUDY.md step 1). The engine encodes each image on a card (Qwen4Vision::encode_gpu, the same tower as Flash-Next's
    // with this model's mm.2 width 5120) and stages here, before the request's prefill: set_vision APPENDS a span of n
    // projector rows (f32 -> f16, the embedding's dtype) that overwrite the gathered embedding rows at prompt positions
    // [t0, t0 + n) on the embed card (qwen4_vis_splice_ranges per piece, after the gather and before layer 0); set_mrope
    // stages the prompt's [3, n] stream-major M-RoPE table (qwen4_build_mrope3) + the decode delta: every piece ropes
    // through rope_imrope3 over its [3, T] slice (qwen4_mrope3_slice: a prompt row from the table, a decode row at
    // position + delta on all streams) while the KV index, the attention bound and the cache length stay the token
    // position. clear_vision() returns to the text path (rope_partial over w.positions, no splice) -- the engine calls it
    // at every generate(), so a text request never ropes through the vision kernel: its bytes are the pre-B45 bytes.
    std::string set_vision(const float* rows_f32, uint32_t t0, uint32_t n_rows);
    void        set_mrope(const int32_t* pos3, uint32_t n_total, int32_t delta);
    void        clear_vision();
    bool        vision_active() const noexcept { return vis_.active(); }
    // Images on the request LANES (2026-10-21, STUDY.md step 3): the same staging per lane. The engine sets a lane's in the
    // request's serial turn (prefix_prepare: the lane is idle, and no stage thread reads it), and a text request clears it.
    // forward_stage splices the lane's rows on the embed card and ropes its prompt pieces through the lane's table; a decode
    // row of the lane (forward_stage's 1-row walk, forward_stage_rows) ropes at position + delta through rope_partial (==
    // rope_imrope3 on equal streams, bit for bit) while the KV index and length stay the token position. The --parallel 1
    // staging above must stay clear while the lanes run.
    std::string set_lane_vision(uint32_t lane, const float* rows_f32, std::span<const std::pair<uint32_t, uint32_t>> spans,
                                const int32_t* pos3, uint32_t n_total, int32_t delta);
    void        clear_lane_vision(uint32_t lane);
    bool        lane_vision_active(uint32_t lane) const noexcept { return lane < lane_vis_.size() && lane_vis_[lane].active(); }

    // ---- 2026-10-21: MTP draft rounds on the request LANES (--spec with --parallel N) --------------------------------
    // spec_step's draft -> verify -> keep, per lane, through the lane pipe. A decoding lane's round: lane_draft runs the MTP
    // head on the lane's last hidden and its next input (V - 1 drafts, sampled with the sampler and seeds their targets
    // will use); ONE pipe step of V rows [next, drafts] runs forward()'s spec-verify walk (card_layers: per-row DeltaNet
    // checkpoints, the batched int-dot rows) on the lane's own KV and DeltaNet state, card by card (forward_stage_verify),
    // keeping every row's logits (lane_round_logits) and hidden; lane_round_keep(lane, kept) then leaves the lane's state at
    // its first `kept` rows (the checkpoint after row kept - 1, the KV lengths) and its hidden at that row. Every other step
    // of the lane (a prompt piece, a 1-row step, a rows group) leaves its last row's hidden too, so the next round can
    // start. Each returned row is the model's logits for that prefix, so the lane's tokens are those of its plain decode
    // with the same sampler and seed (up to the verify rows' rounding: --spec's near-tie note).
    //   init_lane_mtp(V)   V = rows a round (2..16) for every lane; after init_lanes, with the MTP head loaded.
    std::string init_lane_mtp(uint32_t V);
    // 2026-10-22: allocate lane `lane`'s KV / DeltaNet state (+ its round checkpoints) if it has none yet; the lanes'
    // serve calls it when a request lands on the lane. lane_ready: it has them (lane 0 always).
    std::string lane_ensure(uint32_t lane);
    bool        lane_ready(uint32_t lane) const;
    uint32_t    lane_mtp_rows() const noexcept { return lmtp_V_; }
    // 2026-11-29: rows of a round whose drafts are made for several lanes at once (lane_draft_rows); 0 = lane_mtp_rows().
    // One lane's own round (lane_draft) picks its rows, 2..lane_mtp_rows(), from how its drafts have been doing: the
    // rows that give the most tokens per millisecond (a round costs about 32 ms + 4.2 ms a row on two B70s, Q8_0).
    // IE_QWEN35_ROUND_ADAPT=0 = always lane_mtp_rows().
    void        set_lane_group_rows(uint32_t rows) noexcept { lmtp_group_V_ = rows; }
    // more than one lane is decoding: a lane's own round keeps the group's rows too (its rows share steps with the others')
    void        set_lane_alone(bool alone) noexcept { lmtp_alone_ = alone; }
    bool        mtp_window() const noexcept { return mtp_.win_cap != 0; }
    uint64_t    lane_mtp_bytes(uint32_t dev) const;   // what one lane's round state takes on card dev (init_lane_mtp's sum / lanes)
    // out = the V - 1 drafts, or empty when the lane has no hidden for position pos - 1 (a restore, a reset, the lane
    // never stepped since): the caller takes a plain step, which leaves one.
    std::string lane_draft(uint32_t lane, int32_t next, uint32_t pos, const SpecDraftSampling& ds, std::vector<int32_t>& out);
    // 2026-11-29: the drafts of several lanes in one pass (MtpHead::draft_rows_argmax). outs[i] is lane lanes[i]'s
    // drafts, empty when it has no hidden for pos - 1 (a plain step). false: not possible (sampled drafts asked for,
    // fewer than two lanes ready, the head's limits) -- nothing was done and the caller drafts lane by lane.
    bool lane_draft_rows(std::span<const uint32_t> lanes, const int32_t* next, const uint32_t* pos, std::vector<std::vector<int32_t>>& outs);
    // 2026-11-28: the draft rounds of SEVERAL lanes in one step (one stage only: tensor parallel, or one card). Lane
    // lanes[g] runs T[g] rows at pos0[g]; ids = the lanes' rows one after the other. Every weight is read once for all
    // the rows; a lane's stateful parts (the DeltaNet conv and scan with their checkpoints, the KV append and the
    // attention) run on its own rows with the launches forward_stage_verify makes, so a lane's rows are what its own
    // round alone gives. Each lane is left as after forward_stage_verify (lane_round_logits / lane_round_keep).
    std::string forward_stage_verify_rows(uint32_t dev, std::span<const uint32_t> lanes, const int32_t* ids, const uint32_t* T,
                                          const uint32_t* pos0);
    std::string forward_stage_verify(uint32_t dev, uint32_t lane, const int32_t* ids, uint32_t T, uint32_t pos0,
                                     sycl::half* x_host);
    const sycl::half* lane_round_logits(uint32_t lane) const noexcept { return lane < lmtp_.size() ? lmtp_[lane].d_all : nullptr; }
    std::string lane_round_keep(uint32_t lane, uint32_t kept);
    void        lane_mtp_forget(uint32_t lane) noexcept { if (lane < lmtp_.size()) lmtp_[lane].have_h = false; }

private:
    struct VisStage {   // one sequence's staged images: the --parallel 1 path's, or one lane's
        std::vector<Qwen4VisSpan> spans;
        std::vector<sycl::half>   rows;     // concat [sum n, hidden] f16
        std::vector<int32_t>      mrope3;   // [3, n] host
        uint32_t n = 0;                     // the table's length (0 = no table: the text path's rope_partial)
        int32_t  delta = 0;
        bool active() const noexcept { return n != 0 || !spans.empty(); }
    };
    VisStage vis_;                    // --parallel 1
    std::vector<VisStage> lane_vis_;  // [n_lanes()] once init_lanes ran
    std::string vis_append(VisStage& v, const float* rows_f32, uint32_t t0, uint32_t n_rows) const;
    // The piece [start, start + T)'s rope positions onto card dev: w.positions (linear, every path) and, with v's table,
    // w.positions3 ([3, T]); the one place every prefill path uploads them.
    void upload_positions(uint32_t dev, uint32_t start, uint32_t T, const VisStage& v);
    // v's rows over the piece's gathered embedding rows in x (card embed_dev's queue; no-op without spans).
    void splice_vision(sycl::half* x, uint32_t start, uint32_t T, const VisStage& v);
    // Slot banks (batched decode). bank_kv_[slot][dev] / bank_dn_[slot][dev];
    // d_slot_logits_ is an [n_banks, vocab] fp16 staging buffer on head_dev.
    std::vector<std::vector<KvCache>>       bank_kv_;
    std::vector<std::vector<DeltaNetState>> bank_dn_;
    sycl::half* d_slot_logits_ = nullptr;
    uint32_t    n_banks_ = 0, slot_ctx_ = 0;
    // Phase 2 weight handle. A Q8_0 GGUF weight is stored PACKED as SoA int8
    // (no F16 doubling → ~13.5 GB/card): q8_qs[n*K+k] int8 column-contiguous +
    // q8_d[n*(K/32)+b] fp16 per-32-block scale (de-interleaved from on-disk AoS
    // block_q8_0 — bit-exact, no requant). Consumed by gemv_q8_0_soa_q8 on decode
    // and a SoA→fp16 dequant + gemm_fp16 on prefill. Q6_K/Q5_K/Q4_K → the c32 repack (kq,
    // P4 B21; Q4_K 2026-10-20); other tensors (F16, ...) fall back to `fp`. See sgemv().
    struct SplitW {
        int8_t*   q8_qs = nullptr;   // [N*K] int8 (Q8_0-SoA)
        uint16_t* q8_d  = nullptr;   // [N*(K/32)] fp16 bits
        uint32_t  K = 0, N = 0;
        DenseQuantPtr fp;            // fallback when q8_qs == nullptr and kq == kCount
        // P4 B21: a Q6_K / Q5_K / Q4_K weight repacked at load into the c32 streams (gemv_kq_c32.cpp) -- kq names the type
        // (kQ6_K: kq_hi uint8 2-bit plane, kq_sc int8 per 16, kq_d fp16 per 256; kQ5_K: kq_hi uint32 1-bit plane, kq_sc
        // uint16 scale|min per 32, kq_d uint32 d|dmin per 256; kQ4_K: kQ5_K's without kq_hi, which stays null). T = 1 and
        // the rows run gemv_q{6,5,4}k_c32_q8; prefill dequants.
        DType     kq = DType::kCount;
        uint8_t*  kq_lo = nullptr;
        void*     kq_hi = nullptr;
        void*     kq_sc = nullptr;
        void*     kq_d  = nullptr;
        bool int_dot() const noexcept { return q8_qs || kq_lo; }   // the batched int-dot rows route covers it
    };

    // Per-layer weights. EITHER linear (DeltaNet) or full-attn populated; the FFN
    // + the two norms are shared. Mirror Qwen35LayerWeights, sans single-GPU notes.
    struct LayerW {
        bool is_linear = false;
        float* attn_norm = nullptr;            // F32 [hidden]
        float* post_attn_norm = nullptr;       // F32 [hidden]
        SplitW ffn_gate, ffn_up, ffn_down;     // dense SwiGLU
        // full-attn
        SplitW attn_q;                         // joint Q|gate [5120,12288]
        SplitW attn_k, attn_v;                 // [5120,1024]
        SplitW attn_output;                    // [6144,5120]
        float* attn_q_norm = nullptr;          // F32 [head_dim 256]
        float* attn_k_norm = nullptr;          // F32 [head_dim 256]
        // linear (DeltaNet)
        SplitW attn_qkv;                       // fused q|k|v conv input [5120,10240]
        SplitW attn_gate;                      // z-gate input [5120,6144]
        float* ssm_a = nullptr;                // F32 [n_v 48] (A_log)
        DenseQuantPtr ssm_alpha;               // F32→fp16 N-padded proj [5120,64] (small, stays F16)
        DenseQuantPtr ssm_beta;                // F32→fp16 N-padded proj [5120,64]
        float* ssm_conv1d = nullptr; sycl::half* ssm_conv1d_fp16 = nullptr;  // [4,10240]
        float* ssm_dt_bias = nullptr;          // F32 [48]
        float* ssm_norm = nullptr; sycl::half* ssm_norm_fp16 = nullptr;      // [128]
        SplitW ssm_out;                        // [6144,5120]
    };

    // Per-card forward scratch (mirror Qwen35DenseModel's ws_* fields, in a struct
    // so ensure_ws can free+re-alloc on a T-grow). Tracked HERE, not in owned_.
    struct Workspace {
        uint32_t T = 0;
        sycl::half *x = nullptr, *x_normed = nullptr, *attn_block = nullptr;
        int32_t* positions = nullptr;
        int32_t* positions3 = nullptr;   // [3, T] M-RoPE streams (P4 B45 vision; read only while vision is staged)
        int32_t* ids = nullptr;          // [T] input ids (embed_dev only) — persistent,
                                         // was a per-forward malloc/free
        sycl::half* logits = nullptr;    // [vocab] lm_head out (head_dev only) — ditto
        // full-attn
        sycl::half *qg = nullptr;        // [T, N_qg 12288] joint Q|gate
        sycl::half *q = nullptr;         // [T, N_q 6144]
        sycl::half *gate = nullptr;      // [T, N_q] per-head σ-gate
        sycl::half *k = nullptr;         // [T, N_kv 1024]
        sycl::half *v = nullptr;         // [T, N_kv]
        sycl::half *attn_out = nullptr;  // [T, N_q]
        float      *attn_partials = nullptr;  // FA-2 decode partials (T==1)
        uint32_t    partials_ctx = 0;
        AttnGemmScratch ag;              // full_attention_prefill_gemm's scratch (P4 B48; cards with a KV cache)
        // DeltaNet (27B dims: n_v=48, conv_ch=10240, ssm_inner=6144, Vd=6144)
        sycl::half *dn_qkv = nullptr;    // [T, conv_ch 10240]
        sycl::half *dn_conv = nullptr;   // [T, conv_ch]
        sycl::half *dn_z = nullptr;      // [T, SI 6144] z-gate (attn_gate proj)
        float      *dn_qpre = nullptr;   // [T, Vd 6144] fp32 q predelta
        float      *dn_kpre = nullptr;   // [T, Vd] fp32 k predelta
        float      *dn_vpre = nullptr;   // [T, Vd] fp32 v
        float      *dn_g = nullptr;      // [T, Nv 48] fp32 g
        float      *dn_beta = nullptr;   // [T, Nv] fp32 β
        float      *dn_out = nullptr;    // [T, Vd] fp32 recurrence output
        float      *dn_qrep = nullptr;   // [T, Vd] fp32 q post-repeat (16→48 tile)
        float      *dn_krep = nullptr;   // [T, Vd] fp32 k post-repeat
        sycl::half *dn_alpha_h = nullptr;// [T, Nv] fp16 α compacted
        sycl::half *dn_beta_h = nullptr; // [T, Nv] fp16 β compacted
        sycl::half *dn_alpha64 = nullptr;// [T, Nvp 64] fp16 α proj (batched gemm out)
        sycl::half *dn_beta64 = nullptr; // [T, Nvp 64] fp16 β proj
        // FFN
        sycl::half *ffn_gate = nullptr;  // [T, F 17408]
        sycl::half *ffn_up = nullptr;    // [T, F]
        sycl::half *ffn_h = nullptr;     // [T, F]
        sycl::half *tp_rx[2] = {nullptr, nullptr};   // tensor parallel: the other card's partial sums land here ([T, hidden], two in turn)
        // 2026-11-29: this card's partial sums on their way to the other card, in pinned host memory of the shared
        // context ([T, hidden], two in turn). A prompt chunk's sum is 5 MB each way: the peer copy moves it at 5.45 GB/s
        // (960 us), card -> host -> card at ~27 GB/s a hop (390 us), and a chunk makes 128 of them.
        sycl::half *tp_host[2] = {nullptr, nullptr};
    };

    DeviceFleet*  fleet_ = nullptr;
    LayerPlan     plan_;
    Qwen35Config  cfg_;
    uint32_t      n_dev_ = 0;
    std::vector<Workspace> ws_;               // [dev]
    // forward_pipelined's ping-pong feed of card 1 (2026-10-20, GitHub issue #2): pinned in card 1's own context
    // (DeviceAllocator::malloc_host, freed with it), so card 1's async copies never read pageable host memory. Per
    // slot: the residual rows, the positions, the M-RoPE slice; `cap` rows.
    struct PipeFeed { sycl::half* x = nullptr; int32_t* pos = nullptr; int32_t* p3 = nullptr; uint32_t cap = 0; };
    PipeFeed pipe_feed_[2];
    std::string ensure_pipe_feed(uint32_t rows);

    std::vector<LayerW> layers_;              // global index L; ptrs on dev_of_layer[L] (tensor parallel: card 0's halves)

    // ---- tensor parallel (set_tensor_parallel) ----
    bool tp_ = false;
    Qwen35Config tcfg_;                       // one card's dimensions (the head counts and the FFN width halved)
    std::vector<LayerW> layers1_;             // card 1's halves
    const Qwen35Config& wcfg() const noexcept { return tp_ ? tcfg_ : cfg_; }
    const LayerW& lay(uint32_t dev, uint32_t L) const noexcept { return (tp_ && dev == 1) ? layers1_[L] : layers_[L]; }
    bool on_dev(uint32_t L, uint32_t dev) const noexcept { return tp_ || plan_.dev_of_layer[L] == dev; }
    // the sum of the two cards' partial [n] rows into buf on BOTH cards (each card's walk calls it at the same points)
    void tp_ar(uint32_t dev, sycl::half* buf, uint64_t n);
    void tp_bcast_x(uint32_t T);              // card 0's residual rows (the embedding) to card 1
    // fn(0) on the calling thread and fn(1) on the twin thread at once; "" or the first error (a failed walk stops the other)
    std::string tp_each(const std::function<std::string(uint32_t)>& fn);
    void tp_twin_loop();
    std::atomic<uint64_t> tp_seq_[2]{{0}, {0}};
    sycl::event tp_ev_[2][2];
    uint64_t tp_n_[2] = {0, 0};
    std::atomic<bool> tp_abort_{false};
    std::thread tp_thr_;
    std::mutex tp_mu_;
    std::condition_variable tp_cv_, tp_done_cv_;
    const std::function<std::string(uint32_t)>* tp_job_ = nullptr;
    uint64_t tp_go_ = 0, tp_done_ = 0;
    std::string tp_err_;
    bool tp_quit_ = false;
    void*  token_embd_ = nullptr;  DType token_embd_dtype_ = DType::kCount;   // packed AoS (lookup)
    float* output_norm_ = nullptr;
    SplitW output_;                           // lm_head (Q8_0-SoA when packed)

    std::vector<std::vector<void*>> owned_;   // [dev] device ptrs to free
    std::vector<DeltaNetState>      dn_;       // [dev], sized to dev's linear-layer count
    std::vector<KvCache>            kv_;       // [dev], sized to dev's full-attn count
    std::vector<uint32_t>           dn_local_; // [global L] local DeltaNet idx
    std::vector<uint32_t>           kv_local_; // [global L] local KV idx
    std::vector<uint64_t>           dev_bytes_;
    // Phase-2 per-card scratch (NOT in Workspace — weight-sized / T-independent,
    // allocated once): int-dot activation (block_q8_1x, decode) + the SoA→fp16
    // prefill dequant target (grown to the largest weight, reused across projections).
    std::vector<void*>       act_q8_;          // [dev] block_q8_1x [16, Kmax/32] (row 0 =
                                               // decode; rows for T≤16 spec verify)
    MtpHead mtp_;                              // NextN draft head on head_dev (--spec only)
    bool    spec_verify_gemv_ = false;         // route sgemv T∈[2,16] → batched int-dot
    std::vector<sycl::half*> prefill_bt_;       // [dev] fp16 [K*N]max dequant scratch
    std::vector<uint64_t>    prefill_bt_cap_;   // [dev] element capacity
    std::vector<sycl::half*> prefill_dt_;       // [dev] kb-major scale plane of the weight in flight (P4 B48, s8_prefill_on)
    std::vector<uint64_t>    prefill_dt_cap_;   // [dev] element capacity
    // P4 B48: set while a layer loop runs (forward(), stage_card_prefill): sgemv's operands are then workspace buffers
    // of ws_[dev].T rows, so its in-place Q8_0 matmul may round the row count up to kAttnGemmRowStep (a primitive per
    // rounded shape instead of one per prompt length).
    // Per CARD, not one flag (2026-11-28). The padded product writes up to 64 rows, so it may only run inside a layer walk,
    // whose operands are the card's workspace buffers. As ONE flag for the model it was read by the other card's thread:
    // with the layer split, card 0 walking a prompt piece set it while card 1 ran a lane's 3-row draft round, the round's
    // head product (vocab 248,320 wide, a 3-row buffer) was padded to 64 rows and wrote 30 MB past its 1.5 MB buffer, over
    // the small weight buffers of layers 53-55 allocated behind it -- every lane wrote garbage from then on.
    bool sgemv_pad_[4] = {false, false, false, false};

    // Q8_0-SoA aware GEMV: out[T,N] = A[T,K] @ W. Decode (T==1) int-dot; prefill
    // dequant-to-fp16 + gemm; non-Q8_0 → dense::gemv_q_T. Runs on dev's queue.
    // act_ready (P4 B21, T == 1 only): act_q8_[dev] already holds quantize_q8_1(A) from the previous sgemv on the same A
    // (q/k/v, gate/up): skip the identical re-quantize launch.
    sycl::event sgemv(uint32_t dev, const sycl::half* A, const SplitW& w,
                      sycl::half* out, uint32_t K, uint32_t N, uint32_t T, bool act_ready = false,
                      sycl::half* tail16_padding = nullptr);
    // P4 B18: sgemv with its spec-verify route (T 2..16, Q8_0-SoA: the batched int-dot) whatever spec_verify_gemv_ says
    // Consume the current act_q8_ only; never produces or invalidates it.
    sycl::event rows_q8_product(uint32_t dev, const SplitW& w, sycl::half* out, uint32_t K, uint32_t N, uint32_t T);
    sycl::event sgemv_rows(uint32_t dev, const sycl::half* A, const SplitW& w, sycl::half* out, uint32_t K, uint32_t N, uint32_t T);
    // P4 B21: quantize the T activation rows and run the c32 K-quant GEMV (any T; T = 1 is the decode kernel's instance)
    sycl::event kq_gemv(uint32_t dev, const sycl::half* A, const SplitW& w, sycl::half* out, uint32_t K, uint32_t N, uint32_t T,
                        bool act_ready = false);

    // Enqueue one card's prefill walk (forward_stage / forward_pipelined).
    // IE_Q27_TP_TAIL_XMX=1: on a 12q/2kv HD256 TP shard with FP16 cache, a contiguous
    // 2..16-row append at >=8192 cached positions may use split-K instead of tilew.
    // Requires the lane rows workspace and 15 spare KV positions. Default off: FP16 P
    // and split-K reduction are not tilew-bit-exact. See fa2_vec_pf_test --tp-tail.
    // mrope: the chunk's rope reads w.positions3 (rope_imrope3; the caller uploaded the slice), else w.positions.
    void stage_card_prefill(uint32_t dev, uint32_t T, uint32_t start_pos, bool mrope);

    std::string ensure_ws(uint32_t dev, uint32_t max_T);
    void free_ws(uint32_t dev);
    static bool attn_gemm_on();                       // P4 B48: on; IE_QWEN35_ATTN_GEMM=0 off
    static bool s8_prefill_on();                      // P4 B48: on; IE_QWEN35_S8_PREFILL=0 off
    // 2026-11-29: a row group of this many rows or more (a lanes group, several lanes' draft rounds) multiplies its
    // Q8_0 weights on the matrix engine (the prompt chunks' in-place matmul, M = the rows) instead of the batched
    // integer dot, which is ALU-bound from ~6 rows up (ffn_down: 212 us at 4 rows, 388 at 8, 788 at 16). 0 = never.
    // IE_QWEN35_ROWS_S8_MIN (default 6). Such rows are not bit-equal to the same rows decoded alone.
    static uint32_t rows_s8_min();
    bool s8_rows(uint32_t dev, const sycl::half* A, const SplitW& w, sycl::half* out, uint32_t K, uint32_t N, uint32_t T, sycl::event& e);
    static bool dn_scan_on();                         // P4 B48: on; IE_QWEN35_DN_SCAN=0 off
    void card_layers_rounds(uint32_t dev, uint32_t G, const uint32_t* T, const uint32_t* off, const uint32_t* pos0,
                            KvCache* const* kv, DeltaNetState* const* dn, Qwen35SpecCheckpoint* const* ck);
    static bool spec_rows_on();                       // P4 B48: on; IE_QWEN35_SPEC_ROWS=0 off
    static constexpr uint32_t kAttnGemmMinT = 32;     // chunks below this keep the streaming kernels
    void free_all();

    // P4 B18 request lanes: lanes 1..n-1 ([lane - 1][dev]; lane 0 = kv_/dn_), the lane each card's prefill stage and the
    // accessors act on, the last lane step's logits and a rows group's on head_dev.
    std::vector<std::vector<KvCache>>       lane_kv_;
    std::vector<std::vector<DeltaNetState>> lane_dn_;
    std::vector<uint32_t>                   cur_;          // [dev] (load: all 0)
    std::vector<uint64_t>                   lane_bytes_;   // [dev] one extra lane
    uint32_t    max_ctx_ = 0, lane_ctx_ = 0;
    sycl::half* lane_logits_ = nullptr;                    // [vocab] on head_dev
    sycl::half* rows_logits_ = nullptr;                    // [kMaxRows x vocab] on head_dev
    // P4 B26: the rows step's decode-attention partials (kMaxRows slices of rows_partials_floats_) and its per-group row
    // table (kFaDecodeRowsTableBytes), per card with a KV cache (full_attention_fa2_decode_rows; init_lanes allocates
    // them, owned_)
    std::vector<float*> rows_partials_;
    std::vector<void*>  rows_table_;
    std::vector<std::vector<void*>> round_tables_;   // [dev][lane slot in a rounds group] attention plan tables (2026-11-28)
    uint64_t            rows_partials_floats_ = 0;
    // Per-draft conditional acceptance, shared policy for solo lanes and opt-in serial rounds.
    struct RoundPolicy {
        float acc[16] = {0.76f, 0.71f, 0.69f, 0.67f, 0.65f, 0.63f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        uint32_t rows(uint32_t max_rows) const;
        void observe(uint32_t draft_index, bool matched); // zero based; only when the preceding prefix matched
    };
    // P4 B48: spec_step's state.
    struct SpecStep {
        MtpHead::Win win;                                 // serial-only; storage owned by the MTP head
        uint64_t mtp_ids = 0;                             // draft IDs actually returned (excludes lookup)
        uint32_t V = 0;                                   // normal MTP row ceiling (0 = not initialised)
        RoundPolicy policy;
        bool adaptive = false;
        static constexpr uint32_t kAdaptiveMax = 6;
        uint64_t width_rounds[kAdaptiveMax + 1] = {};     // adaptive normal rounds by total verify rows
        std::vector<Qwen35SpecCheckpoint> ckpts;          // [dev]
        std::vector<std::vector<uint32_t>> kvsnap;        // [dev][layer] KV lengths before the round
        sycl::half* d_hid = nullptr;                      // [V, H]     hidden rows of the last forward (head card)
        sycl::half* d_all = nullptr;                      // [V, vocab] logits rows of the last verify (head card)
        sycl::half* h_last = nullptr;                     // [H]        the hidden of position h_pos
        bool     have_h = false;
        uint32_t h_pos = 0;
        uint32_t base = 0, n_rows = 0, next = 0;          // the pending round: rows at base.., `next` = the row to hand out
        std::vector<int32_t> vin, drafted;
        uint32_t win_fwd = 0, win_tok = 0, cooldown = 0;  // the rate window and the plain steps left of a cooldown
        uint64_t rounds = 0, hits = 0, plain = 0, cooldowns = 0;   // IE_QWEN35_PROFILE
        Ds41NgramIndex idx;                               // P4 B52: the token history, for lookup drafts
        bool     idx_on = false, look_round = false;
        uint32_t cap = 0;                                 // exact lookup row limit (checkpoint allocation >= cap and V)
        uint64_t look_rounds = 0, look_rows = 0, look_hits = 0;
        // P4 B52 (4): a FAST lookup round -- more rows than `cap`, run through the prefill kernels with no per-row
        // checkpoints; the state before the round is kept (snap_*) and, when a row is not followed, restored and the
        // followed rows are run again.
        uint32_t fast_rows = 0;                           // 0 = off
        bool     fast_round = false;
        std::vector<float*>      snap_state;              // [dev]
        std::vector<sycl::half*> snap_conv;               // [dev]
        std::vector<sycl::half>  scratch_logits;          // host, for the re-run
        uint64_t fast_rounds = 0, fast_redo = 0;
        // Probe first: a lookup starts as a checkpointed round of at most `cap` rows; only after a lookup round whose
        // rows were ALL followed may the next one be fast. A lookup round with fewer than 2 rows followed blocks
        // lookups for the next kLookBlock tokens.
        uint32_t look_streak = 0, look_block = 0;
    };
    SpecStep ss_;
    // 2026-10-21: one lane's MTP round state (init_lane_mtp)
    struct LaneMtp {
        std::vector<Qwen35SpecCheckpoint>  ck;       // [dev] (cards with DeltaNet layers)
        std::vector<std::vector<uint32_t>> kvsnap;   // [dev][full layer] the KV lengths before the round
        sycl::half* d_all  = nullptr;                // [V, vocab] the round's logits rows (head card)
        sycl::half* d_hid  = nullptr;                // [V, H]     the round's hidden rows
        sycl::half* h_last = nullptr;                // [H]        the hidden of position h_pos
        bool     have_h = false;
        uint32_t h_pos = 0;
        uint32_t base = 0, rows = 0;                 // the round that landed: rows at base..
        bool     ready = false;                      // 2026-10-22: ck / kvsnap built (a lazy lane builds them when it fills)
        bool     long_round = false;                 // 2026-11-29: the round in flight uses long_ck_
        // 2026-11-29: the draft head's context window of this lane's conversation (MtpHead::Win), the round's input
        // tokens (row r's input = the token at base + r), and the last prompt piece's newest hidden rows, whose context
        // rows are made at the lane's first draft after it (pf_n rows from position pf_pos0; pf_tok[i] = the token
        // after row i)
        MtpHead::Win win;
        std::vector<int32_t> round_tok;
        sycl::half* pf_h = nullptr;
        std::vector<int32_t> pf_tok;
        uint32_t pf_n = 0, pf_pos0 = 0;
        static constexpr uint32_t kPfRows = 64;
        RoundPolicy policy;
    };
    std::vector<LaneMtp> lmtp_;
    uint32_t lmtp_V_ = 0, lmtp_group_V_ = 0;
    bool     lmtp_alone_ = true;
    // Every lane's own round checkpoints hold the group's rows; the rows above them (a lone lane's longer round) use ONE
    // shared set, long_ck_ (72 MiB a row and card: allocating six rows per lane can prevent a fifth lane from fitting).
    // Only a lane that decodes alone takes a long round, so one set is enough.
    uint32_t lane_group_rows() const noexcept { return lmtp_group_V_ >= 2 ? std::min(lmtp_group_V_, lmtp_V_) : lmtp_V_; }
    std::vector<Qwen35SpecCheckpoint> long_ck_;   // [dev]
    // The long set gives its memory back when a new lane needs it (drop_long_rounds, from the lanes' lane_usable): a
    // conversation alone keeps its long rounds, several at once get their lane. Not allocated again until the next load.
    mutable std::mutex long_mu_;
    bool     long_off_ = false;
    uint32_t long_busy_ = 0;                      // lane + 1 whose long round is in flight
    void     long_round_done(uint32_t lane);      // that lane's round is no longer in flight
public:
    uint64_t long_rounds_bytes() const;           // the most on one card (0: none / given back)
    bool     drop_long_rounds();                  // true: freed now (false: nothing to free, or a long round is in flight -- freed when it lands)
private:
    // 2026-10-22: a lane's KV / DeltaNet state (and its round checkpoints) are allocated when a request first lands on it
    // (lane_ensure, from the lanes' prefix_prepare), not at the load; IE_QWEN35_LANES_EAGER=1 = at the load as before.
    std::mutex lanes_mu_;
    bool       lanes_lazy_ = true;
    std::string lane_mtp_alloc(uint32_t lane);
    std::vector<uint64_t> lmtp_bytes_;              // [dev] the sum over the lanes
    // the head card leaves row `row` of ws_[head].x (the final residual, before output_norm) as the lane's hidden of `pos`
    void lane_keep_hidden(uint32_t lane, uint32_t row, uint32_t pos);
    // the lane's pending prompt rows into its window (before a draft)
    void lane_win_catch_up(uint32_t lane);
    // forward()'s per-card layer walk over `kv` / `dn` (2026-10-21; forward_stage_verify runs it on a lane's state): ws_[dev].x
    // and .positions hold the T rows; ckp = the per-row DeltaNet checkpoints (null = none); verify = the per-row-exact verify
    // leaves (sgemv's own route follows spec_verify_gemv_ or the calling thread's lane-verify flag); mrope = rope through
    // w.positions3; vpart / vtable / vfloats = the verify rows' attention partials (null = the per-row loop); mark(q, 0
    // DeltaNet | 1 attention | 2 FFN) after each block (forward()'s profiler; null = none).
    void card_layers(uint32_t dev, uint32_t T, uint32_t start_pos, KvCache& kv, DeltaNetState& dn, Qwen35SpecCheckpoint* ckp,
                     bool verify, bool mrope, float* vpart, void* vtable, uint64_t vfloats,
                     const std::function<void(sycl::queue&, int)>* mark);

    // P4 B48: the spec verify's own partials / table (forward()'s verify rows on ONE cache; allocated at the first verify,
    // in owned_), so that --spec without request lanes has them too.
    std::vector<float*> vrows_partials_;
    std::vector<void*>  vrows_table_;
    uint64_t            vrows_partials_floats_ = 0;
    KvCache&       kv_at(uint32_t dev) { return cur_[dev] ? lane_kv_[cur_[dev] - 1][dev] : kv_[dev]; }
    DeltaNetState& dn_at(uint32_t dev) { return cur_[dev] ? lane_dn_[cur_[dev] - 1][dev] : dn_[dev]; }
    KvCache&       lane_kv(uint32_t lane, uint32_t dev) { return lane ? lane_kv_[lane - 1][dev] : kv_[dev]; }
    DeltaNetState& lane_dn(uint32_t lane, uint32_t dev) { return lane ? lane_dn_[lane - 1][dev] : dn_[dev]; }
    std::string embed_rows(const int32_t* ids, uint32_t n);   // card 0: n ids -> ws_[embed_dev].x (host ids)
};

}  // namespace ie
