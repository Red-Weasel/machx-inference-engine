// include/ie/qwen4exp.hpp — Qwen3.8-Flash-Next (`qwen4exp`) model runtime.
//
// Campaign #3 (docs/qwen4-flash-next-port-campaign.md). Op-level ground truth
// lives in docs/qwen4/1*.md — every layout note below cites those specs.
//
// v0 bring-up placement (single B70, correctness before speed):
//  - DEVICE, F16: every non-expert matrix (attn, DeltaNet, HC up/down, shexp,
//    ple_key/ple_value, embeddings, lm_head), dequantized host-side at load.
//    ~17.2 GiB — fits one 32 GB card with KV + workspaces to spare. Native
//    quant residency (Q8_0 SoA etc.) is a later perf phase.
//  - DEVICE, F32: norms, hc gammas + inject, router (fp32 per spec 15), ssm
//    alpha/beta ([K, 64]-padded F16 like qwen35 — the one transposed layout),
//    ssm a/dt/conv, ple conv + gammas.
//  - HOST (GGUF mmap, raw quant): the 3 routed-expert banks per block
//    (gate/up Q4_K or Q5_K, down Q5_1; streamed + dequantized per token by the
//    MoE path) and the 26.8 GiB IQ4_NL PLE table (row-gather at hash time,
//    spec 12 §6).
#pragma once

#include <cstdio>

#include "ie/prefill_gemm.hpp"       // AttnGemmScratch (P4 B49)
#include "ie/allocator.hpp"
#include "ie/deltanet_state.hpp"
#include "ie/gguf.hpp"
#include "ie/kv_cache.hpp"
#include "ie/model_config.hpp"
#include "ie/qwen4_bank.hpp"
#include "ie/qwen4_hc.hpp"
#include "ie/qwen4_ple.hpp"

#include <sycl/sycl.hpp>
#include <utility>
#include <string_view>

#include <thread>
#include <unordered_map>
#include <atomic>
#include <cstdint>
#include <deque>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace ie {

// W8 (Q8-SoA) dense residency default: ON since the 2026-08-27 PPL gate
// (streaming +0.42% / chunked-prefill −0.90% vs F16; spec lossless + bvs
// bit-exact under Q8). IE_Q4E_DENSE_Q8=0 (or "off") restores F16 dense.
// Only tensors stored Q8_0 in the GGUF take the SoA path (load-site rule);
// everything else stays F16 regardless of this switch.
inline bool qwen4exp_dense_q8() noexcept {
    const char* v = std::getenv("IE_Q4E_DENSE_Q8");
    return !(v && (v[0] == '0' || v[0] == 'o' || v[0] == 'O'));
}

// Device weights for one block. Pointers are F16 unless noted. Layout classes:
//  - projection matrices consumed by gemv_fp16 are TRANSPOSED to [K, N]
//    row-major (W[k*N+n]) at load, per the gemv_fp16 contract in ops.hpp;
//  - the HC up/down mats keep GGUF-NATIVE row-per-output order — that is the
//    layout contract of the qwen4_hc kernels (qwen4_hc.hpp);
//  - token_embd keeps GGUF-native [vocab rows of hidden] for row-gather;
//  - ssm_alpha/beta use the qwen35 [K, 64]-padded transposed layout.
// Null when the tensor does not exist on this block (DeltaNet vs full-attn vs
// PLE schedule — Qwen4ExpConfig::is_full_attn()).
struct Qwen4ExpLayer {
    // -- hyper-connections (spec 11): both sites on every block -------------
    sycl::half* hc_attn_up     = nullptr;  // [320 -> 10240]
    sycl::half* hc_attn_down   = nullptr;  // [10240 -> 320]
    float*      hc_attn_norm   = nullptr;  // [10240] gamma, (1+w) pre-folded
    float*      hc_attn_inject = nullptr;  // [10240, 4]
    sycl::half* hc_ffn_up      = nullptr;
    sycl::half* hc_ffn_down    = nullptr;
    float*      hc_ffn_norm    = nullptr;
    float*      hc_ffn_inject  = nullptr;
    // [K, N]-transposed copies for the T>16 prefill mix's gemm_fp16 path
    // (built once at init_runtime; ~26 MB/layer). v2 keeps the [N, K]
    // originals — its per-token GEMV wants row-contiguous outputs.
    sycl::half* hc_attn_up_t   = nullptr;
    sycl::half* hc_attn_down_t = nullptr;
    sycl::half* hc_ffn_up_t    = nullptr;
    sycl::half* hc_ffn_down_t  = nullptr;

    // Q8_0-SoA residency (perf: native int-dot GEMV, half the F16 reads).
    // When .qs != nullptr the F16 copy is NOT allocated and the projection
    // runs gemv_q8_0_soa_q8_* on quantize_q8_1 activations (qwen35-certified
    // pattern). Layout: qs[n*K + b*32 + i], d[n*(K/32) + b] (exact copy of
    // qwen35_split's build_split repack).
    // qs [N][K] int8 + d n-major [N][K/32] f16 (the decode-GEMV planes) +
    // dt KB-major [K/32][N] f16 (the oneDNN s8 prefill GEMM's scale plane —
    // oneDNN consumes attr scales in plain layout; handing it the n-major
    // plane is the documented 125x-wrong trap).
    struct Q8W { int8_t* qs = nullptr; uint16_t* d = nullptr;
                 uint16_t* dt = nullptr; };
    // The HC mixing matrices' Q8_0 blocks as the file stores them (IE_Q4E_HC_Q8, 2026-11-08): the decode / verify mixes read
    // these (qwen4_hc_mix_v2's Qwen4HcQ8) instead of the F16 copies above. Empty when the file's tensor is not Q8_0.
    // The up planes are lane-interleaved (qwen4_hc_q8_interleave_up); their dt plane is unused.
    Q8W hc_attn_down_q8, hc_attn_up_q8, hc_ffn_down_q8, hc_ffn_up_q8;

    // -- Gated DeltaNet (spec 13; linear blocks only) -----------------------
    sycl::half* attn_qkv  = nullptr;   // [2560 -> 10240] fused Q|K|V (F16 fallback)
    Q8W         qkv_q8;                //   ... or Q8_0-SoA
    sycl::half* attn_gate = nullptr;   // [2560 -> 6144] output-gate stream z
    Q8W         gate_q8;
    sycl::half* ssm_alpha = nullptr;   // TRANSPOSED [2560, 64] (48 cols + zero pad), qwen35 convention
    sycl::half* ssm_beta  = nullptr;   // TRANSPOSED [2560, 64]
    float*      ssm_a     = nullptr;   // [48]  (= -exp(A_log), GGUF-precomputed)
    float*      ssm_dt    = nullptr;   // [48]  dt bias
    sycl::half* ssm_conv  = nullptr;   // [4, 10240] depthwise conv (F16 per depthwise_conv1d_causal)
    sycl::half* ssm_norm  = nullptr;   // [128] gated-RMS weight (raw, no +1)
    sycl::half* ssm_out   = nullptr;   // [6144 -> 2560]
    Q8W         out_q8;

    // -- full attention + QSA indexer (spec 10; il%4==3 only) ---------------
    sycl::half* attn_q      = nullptr;  // [2560 -> 12288] per-head [q|gate] interleaved
    Q8W         q_q8;                   //   ... or Q8-SoA (requantized at load)
    sycl::half* attn_k      = nullptr;  // [2560 -> 512]
    sycl::half* attn_v      = nullptr;  // [2560 -> 512]
    sycl::half* attn_output = nullptr;  // [6144 -> 2560]
    Q8W         attnout_q8;             //   ... or Q8-SoA (requantized at load)
    float*      attn_q_norm = nullptr;  // [256]
    float*      attn_k_norm = nullptr;  // [256]
    sycl::half* idx_q_proj  = nullptr;  // [2560 -> 512]  (BF16 in file -> F16)
    sycl::half* idx_k_proj  = nullptr;  // [2560 -> 128]
    float*      idx_q_norm  = nullptr;  // [128] gamma, (1+w) pre-folded
    float*      idx_k_norm  = nullptr;  // [128]

    // -- MoE (spec 15): router + shared expert device-resident --------------
    // Router W downcast to F16 for the GPU GEMV (qwen3next-certified pattern);
    // the softmax itself runs fp32 on host (route_from_logits).
    sycl::half* ffn_gate_inp       = nullptr;  // [2560 -> 512] transposed [K,N]
    sycl::half* ffn_gate_inp_shexp = nullptr;  // [2560] shared-expert scalar gate
    sycl::half* ffn_gate_shexp     = nullptr;  // [2560 -> 640]
    Q8W         shg_q8;                        //   ... or Q8-SoA (requant)
    sycl::half* ffn_up_shexp       = nullptr;  // [2560 -> 640]
    Q8W         shu_q8;                        //   ... or Q8-SoA (requant)
    sycl::half* ffn_down_shexp     = nullptr;  // [640 -> 2560]
    Q8W         shd_q8;                        //   ... or Q8-SoA (requant)

    // -- routed expert banks: HOST, raw GGUF quant (streamed) ---------------
    const GgufTensorInfo* gate_exps = nullptr;  // [2560, 640, 512] Q4_K (2 blocks Q5_K)
    const GgufTensorInfo* up_exps   = nullptr;  // [2560, 640, 512] Q4_K (2 blocks Q5_K)
    const GgufTensorInfo* down_exps = nullptr;  // [640, 2560, 512] Q5_1 (5 blocks Q8_0)

    // Runtime view of each bank: fast path streams the RAW quant slice
    // (Q4_K gate/up via gemv_q4_K_q8, Q5_1 down via gemv_q5_1); any other
    // dtype is pre-dequantized at load to a host F16 [E][K,N]-transposed
    // fallback consumed by gemv_fp16.
    struct BankView {
        const uint8_t*    raw = nullptr;   // host mmap, native path (else null)
        DType             dt  = DType::kCount;
        const sycl::half* f16 = nullptr;   // host F16 fallback (else null)
        // 2026-10-22: the draft head's experts as device Q8_0 SoA (gemv_q8_0_soa_f16_g's layout: per expert qs [N][K],
        // d [N][K/32]); half the F16 bank's VRAM, the draft is a proposal so the output is untouched
        const int8_t*     q8  = nullptr;
        const uint16_t*   q8d = nullptr;
        uint64_t slice_bytes = 0;          // per-expert bytes of the ACTIVE repr
        // 2026-11-07: a raw bank in Q8_0 / Q5_K / Q6_K / Q5_0 / Q4_0 (qwen4_bank.hpp's A16 kernels); raw && !kq is the
        // Q4_K gate/up or Q5_1 down bank of the original int-dot / Q5_1 families.
        bool  kq   = false;
        BankQ kind = BankQ::kQ8_0;
        uint32_t K = 0, N = 0;
    };
    BankView gate_bv, up_bv, down_bv;

    // -- PLE (spec 12; ple.layers blocks only, blk.1 on the real file) ------
    sycl::half* ple_key        = nullptr;  // [2560 -> 10240]
    sycl::half* ple_value      = nullptr;  // [2560 -> 2560]
    float*      ple_conv       = nullptr;  // [4, 10240] depthwise, dilation 3
    float*      ple_norm_query = nullptr;  // [10240] gammas, (1+w) pre-folded
    float*      ple_norm_key   = nullptr;
    float*      ple_norm_conv  = nullptr;
};

// The MTP draft head's two file layouts (Qwen4ExpModel::load_mtp). (a) scripts/mtp_to_gguf.py: general.architecture
// "qwen4exp-mtp", tensors mtp.<name>, F16/F32, the fusion as fc_embedding + fc_hidden. (b) llama.cpp's nextn export
// (convert_hf_to_gguf since PR 27742; unsloth's MTP/mtp-*.gguf, and a main file converted without --no-mtp):
// general.architecture "qwen4exp", qwen4exp.nextn_predict_layers >= 1, the block's own tensors at blk.<B>.<name> with
// B = block_count - nextn_predict_layers, the fusion fused as blk.<B>.nextn.eh_proj [in 2H, out H] = [fc_embedding | fc_hidden]
// along the input (eh_proj([e ; h]) = fc_embedding(e) + fc_hidden(h)), pre_fc_norm_embedding / _hidden as nextn.enorm /
// nextn.hnorm, the output mixer as nextn.hc_head_{norm,down,up}. Verified 2026-11-07 on unsloth's
// mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf against our F16 head: every norm gamma bit-equal (the +1 fold is the converter's),
// eh_proj columns [0,H) = fc_embedding and [H,2H) = fc_hidden within Q8_0 rounding.
// The nextn block index of a reader, or -1 when the file is not in layout (b).
inline int qwen4exp_mtp_nextn_block(const GgufReader& g) {
    const KvRef* ak = g.find_kv("general.architecture");
    const std::string a = ak ? std::string(ak->as_string()) : std::string("qwen4exp");
    const std::string P = (a == "qwen4" || a == "qwen4moe" ? a : std::string("qwen4exp")) + ".";   // (2026-11-08: the file's prefix)
    const KvRef* bc = g.find_kv(P + "block_count");
    const KvRef* nn = g.find_kv(P + "nextn_predict_layers");
    if (!bc || !nn || nn->as_uint() == 0 || nn->as_uint() >= bc->as_uint()) return -1;
    const int b = int(bc->as_uint() - nn->as_uint());
    return g.find_tensor("blk." + std::to_string(b) + ".nextn.eh_proj.weight") ? b : -1;
}
// The layout-(b) name of an engine-layout tensor ("mtp.<name>"; "mtp.eh_proj.weight" names the fused projection);
// nextn_blk < 0 or a name outside mtp.* returns the name unchanged.
inline std::string qwen4exp_mtp_tensor_name(std::string_view engine_name, int nextn_blk) {
    if (nextn_blk < 0 || engine_name.substr(0, 4) != "mtp.") return std::string(engine_name);
    std::string_view rest = engine_name.substr(4);
    static constexpr std::pair<std::string_view, std::string_view> kFusion[] = {
        {"pre_fc_norm_embedding.weight", "nextn.enorm.weight"},    {"pre_fc_norm_hidden.weight", "nextn.hnorm.weight"},
        {"eh_proj.weight", "nextn.eh_proj.weight"},                 {"out_hc_norm.weight", "nextn.hc_head_norm.weight"},
        {"out_hc_down.weight", "nextn.hc_head_down.weight"},        {"out_hc_up.weight", "nextn.hc_head_up.weight"}};
    for (const auto& [ours, theirs] : kFusion) if (rest == ours) rest = theirs;
    return "blk." + std::to_string(nextn_blk) + "." + std::string(rest);
}
// Splits a dequantised eh_proj (row-major [H rows][2H] = GGUF [in 2H, out H]) into the two [K, N] = [H, H] F16 operands the
// head's gemm_fp16 reads: fc_embed from the first H input columns, fc_hidden from the last H (the host F16 rounding the
// engine-layout path applies to its F16 tensors).
inline void qwen4exp_mtp_split_eh_proj(const float* eh, uint32_t H, sycl::half* fc_embed_kn, sycl::half* fc_hidden_kn) {
    for (uint64_t n = 0; n < H; ++n)
        for (uint64_t k = 0; k < H; ++k) {
            fc_embed_kn[k * H + n]  = sycl::half(eh[n * 2 * H + k]);
            fc_hidden_kn[k * H + n] = sycl::half(eh[n * 2 * H + H + k]);
        }
}

// A merged [a | b] weight -- llama.cpp's converter (since 2026-10-25, +7 % decode there) stacks two matrices that read the
// same input along the OUTPUT dimension: attn_qkv_gate = [attn_qkv | attn_gate], ssm_beta_alpha = [ssm_beta | ssm_alpha],
// hc_{attn,ffn}_down_inject = [hc_*_down | hc_*_inject] -- split into two views at output column n_a. Block-quantised rows
// are whole per output column, so each half is a byte range of the merged tensor; the views keep its name and dtype. False
// when the shape cannot be split that way (not 2-D, n_a past the end, a row count that does not divide the bytes).
inline bool qwen4exp_split_merged(const GgufTensorInfo& m, uint64_t n_a, GgufTensorInfo& a, GgufTensorInfo& b) {
    if (m.n_dims != 2 || n_a == 0 || m.shape[1] <= n_a) return false;
    const uint64_t row_bytes = m.shape[1] ? m.nbytes / m.shape[1] : 0;
    if (row_bytes == 0 || row_bytes * m.shape[1] != m.nbytes) return false;
    a = m; a.shape[1] = n_a;              a.nbytes = row_bytes * n_a;
    b = m; b.shape[1] = m.shape[1] - n_a; b.nbytes = row_bytes * b.shape[1];
    b.offset_in_data = m.offset_in_data + a.nbytes;
    if (m.data) b.data = m.data + a.nbytes;
    return true;
}

class Qwen4ExpModel {
public:
    ~Qwen4ExpModel();

    // Loads onto `alloc`'s device (single-GPU v0). `g` must outlive the model:
    // the routed-expert banks and the PLE table stay host-resident inside its
    // mmap. `vram_budget_bytes` gates projected device residency BEFORE any
    // upload (0 = default 28 GiB); IE_ALLOW_OOM=1 bypasses.
    // `layer_lo`/`layer_hi` restrict this instance to blocks [lo, hi) — the
    // 2-GPU pipeline loads one instance per card (globals bind by role:
    // token_embd/PLE with layer 0's owner, lm_head/output_hc with the tail).
    std::string load(DeviceAllocator& alloc, const GgufReader& g,
                     const Qwen4ExpConfig& cfg, uint64_t vram_budget_bytes = 0,
                     uint32_t layer_lo = 0, uint32_t layer_hi = UINT32_MAX);

    const Qwen4ExpConfig& config() const noexcept { return cfg_; }
    const Qwen4ExpLayer&  layer(uint32_t il) const { return layers_[il]; }
    // The 8-bit HC weights a mixing site reads at decode (IE_Q4E_HC_Q8), by the site's F16 down matrix; null = F16.
    const Qwen4HcQ8* hc8_site(const sycl::half* down) const { return hc8_for(down); }

    // Globals (device, F16/F32 as noted).
    sycl::half* token_embd = nullptr;   // [vocab, 2560] row-gather source (null once embed_to_host moved it)
    // 2026-11-10 (IE_Q4E_HOST_EMBED, default on; =0 keeps the table on the card): the token embedding in system RAM. The
    // F16 table is 1.2 GiB on the head stage's card AND on the tail's (the draft head embeds 1-3 rows a round from it) --
    // 17 expert slots a layer on each. init_runtime reads the uploaded table back (the same bytes), frees it, and the
    // forwards gather their rows on the host and upload them (5 KiB a row) before the cache is sized.
    std::vector<sycl::half> token_embd_host_;
    sycl::half* emb_stage_ = nullptr;   // pinned [max_chunk, H]: the rows on their way to emb_
    sycl::event emb_ev_;                // the last upload from emb_stage_
    bool has_embed() const noexcept { return token_embd != nullptr || !token_embd_host_.empty(); }
    std::string embed_to_host();
    sycl::event embed_rows(const int32_t* ids_host, uint32_t T);
    sycl::half* lm_head    = nullptr;   // [2560 -> vocab] (F16 fallback)
    Qwen4ExpLayer::Q8W lmh_q8;          //   ... or Q8_0-SoA
    sycl::half* out_hc_up   = nullptr;  // [320 -> 10240] final HC merge (spec 11 §5)
    sycl::half* out_hc_down = nullptr;  // [10240 -> 320]
    sycl::half* out_hc_up_t   = nullptr;  // [K, N] copies (prefill mix gemm)
    sycl::half* out_hc_down_t = nullptr;
    Qwen4ExpLayer::Q8W out_hc_down_q8, out_hc_up_q8;   // the file's Q8_0 blocks (IE_Q4E_HC_Q8)
    float*      out_hc_norm = nullptr;  // [10240]
    const GgufTensorInfo* ple_table = nullptr;  // [160, 320001536] IQ4_NL or Q8_0 (community GGUFs), host
    DType                 ple_dt    = DType::kIQ4_NL;   // its dtype (checked at load; the gather's row layout)
    // P4 B49: the table is read at random, 16 rows a token, straight from the file mapping; cold, a row is a page fault
    // served from disk (measured 2026-10-04: ~130 us a row, 39 % of a first read of 7,933 tokens, 241 against 487
    // tok/s for a repeated prompt). The load starts one background pass that reads the whole table into the page
    // cache; IE_Q4E_PLE_PREFETCH=0 turns it off, =wait makes the load wait for it. Stopped and joined in free_all.
    std::thread       ple_prefetch_;
    std::atomic<bool> ple_prefetch_stop_{false};

    uint64_t device_bytes() const noexcept { return dev_bytes_; }
    uint64_t host_bank_bytes() const noexcept { return host_bytes_; }

    // -- runtime (v0, single GPU; correctness before speed) -----------------
    // init_runtime: KV (12 full-attn layers) + DeltaNet state (36 linear) +
    // PLE conv state + all workspaces for chunks up to `max_chunk` tokens.
    // forward: run T tokens at absolute position `start_pos`; when
    // `logits_out` != nullptr the LAST token's fp16 logits [vocab] are written
    // there (device pointer; model-owned logits() buffer is also valid).
    // v0 attention is EXACT dense attention, which equals QSA only while
    // start_pos + T <= indexer.top_k + compress_ratio - 1 (2051 on the real
    // file) — beyond that forward() refuses honestly (QSA lands next).
    // lanes / lane_ctx (P4 B8): request lanes 1..lanes-1 at lane_ctx positions (0 = max_ctx; at most max_ctx), allocated
    // before the expert cache and taken out of its budget. lanes <= 1 (the default) allocates nothing new.
    // vram_share (2026-11-02): stages that share one card (IE_Q4E_LOGICAL_CARDS, the run2 gate) each take 1/share of the
    // card's free memory for their expert cache -- this stage's share counts itself and the stages still to be placed
    // after it on the same card (the last one takes what is left). 1 = the whole card, as on a real N-card box.
    std::string init_runtime(uint32_t max_ctx, uint32_t max_chunk, uint32_t lanes = 1, uint32_t lane_ctx = 0,
                             uint32_t vram_share = 1, bool defer_cache = false);
    // defer_cache = true: init_runtime leaves the expert cache unsized; init_ecache(share) sizes it later (the stages that
    // share a card: every context and the tail's head first, then the caches in chain order from what is really left).
    std::string init_ecache(uint32_t vram_share = 1);

    // -- P4 B8: request lanes (docs/qwen4exp/P4_B8_LANES.md) ----------------
    // A lane is one sequence's state on this stage: the KV of the full-attention layers, the QSA indexer's raw and pooled
    // keys + blk_done, the DeltaNet state + conv, the PLE conv + history, the prompt-cache snapshot, the vision/M-RoPE
    // staging and the lane's capacity. Lane 0 is the state init_runtime always allocated; with one lane (the default)
    // nothing new is allocated and select_lane(0) is a no-op, so the launches are the pre-lane ones. select_lane swaps
    // the lane's state into the live members (pointers, no copy), so a stage runs one lane at a time; the card pipe gives
    // each stage its own host thread (Glm5LanePipe). Workspaces and the expert cache are shared (the cache holds
    // immutable weight copies: numerics never depend on it). Refused with the MTP head and in spec-verify mode.
    std::string select_lane(uint32_t lane);
    uint32_t n_lanes() const noexcept { return lanes_.empty() ? 1u : uint32_t(lanes_.size()); }
    uint32_t lane() const noexcept { return lane_; }
    uint32_t lane_ctx(uint32_t lane) const noexcept;   // a lane's capacity (positions)
    uint64_t lane_bytes() const noexcept { return lane_bytes_; }   // ONE extra lane's device bytes here (0 with one lane)
    // 2026-10-23: LAZY lanes (IE_Q4E_LAZY_LANES=0 = eager, as before). init_runtime allocates nothing for lanes 1..N-1 and
    // the expert cache takes the one-lane budget (the eager load gave three idle lanes 20 % of the resident experts).
    // lane_ensure(lane), from the lanes' serial turn (no step in flight on this stage), gives lane_slots() slots a layer
    // back from the cache (ecache_shrink: a smaller buffer per layer, its most recently used slots compacted into it, the
    // old one freed, the page-alias self-test again over the new buffers) and allocates the lane's state -- and its MTP
    // head state when the head is loaded. Lane 0's head state (its KV at the whole --ctx) is lazy too. lane_ready: the
    // lane has its state (lane 0 always). The admission rule (>= kQ4eLaneMinSlots a layer once every lane is awake) is
    // checked at the load as before.
    std::string lane_ensure(uint32_t lane);
    bool        lane_ready(uint32_t lane) const noexcept { return lane < lane_ready_.size() ? lane_ready_[lane] != 0 : lane == 0; }
    uint32_t    lane_slots() const noexcept { return lane_slots_; }
    uint32_t    ecache_slots_floor() const noexcept;   // the slots a layer once every lane and lane 0's head state are awake
    uint32_t    rows_max_floor() const noexcept;       // rows_max() at that floor: the lane pipe's group cap
    // 2026-10-23: the spec-verify checkpoint slabs (forwards of up to 8 rows) allocated by init_runtime, before the expert
    // cache is sized, instead of at the first verify forward (the lanes' MTP rounds verify on both stages)
    void        set_verify_rows(uint32_t rows) noexcept { want_verify_ = rows > 0; }
    uint32_t ecache_slots() const noexcept { return ecache_slots_; }
    std::string forward(const int32_t* tokens_host, uint32_t T, uint32_t start_pos,
                        sycl::half* logits_out);
    // Pipeline stage entry: wide_in_host == nullptr -> embed here (needs
    // layer_lo == 0); wide_out_host != nullptr -> stop after our blocks and
    // download the wide state; otherwise run final merge + lm_head (needs
    // layer_hi == n_layers). tokens_host is required whenever this range owns
    // the PLE block.
    // wide_in_device: this range's wide input already sits in wide_ (the
    // previous stage PUSHED it over P2P) — wide_in_host is ignored.
    // Per-slot suspend/resume for interleaved serving (the 27B Phase-1b
    // HostSlotStash pattern): the FULL per-generation state — KV prefix
    // packed by depth, QSA indexer caches (raw keys + pooled block keys +
    // blk_done), DeltaNet state/conv, PLE conv+hist — lands in host RAM.
    // Unlike snapshot()/restore() (prompt-cache rewind of ONE conversation,
    // which can leave KV content in place), a suspended slot's cache rows
    // WILL be overwritten by the next slot, so content is copied both ways.
    // stash leaves the live state untouched; unstash overwrites it and sets
    // the depth markers. MTP state is NOT stashed (parallel serving runs
    // plain decode; refuse spec+parallel at the call site).
    // P4 B15: the same state over a byte-buffer type -- std::vector<uint8_t> (SlotState, the callers above, unchanged) or
    // PinnedBytes (pinned host USM: Flash-Next lanes' shared-prefix store, multi-hundred-MB copies).
    template <class Buf>
    struct SlotStateT {
        Buf  kv_k, kv_v;                    // [L_full*n_kv][depth*hd] f16 packed
        Buf  idxk;                          // [nf][depth*idx_hd] f16 packed
        Buf  blkk;                          // [nf][ceil(depth/4)*idx_hd] f32
        Buf  dns, dnc;                      // DeltaNet f32 state + f16 conv
        Buf  ple;                           // PLE conv f32 (empty if no PLE)
        PleHistory            hist{};
        std::vector<uint32_t> blk_done;
        uint32_t              depth = 0;
    };
    using SlotState = SlotStateT<std::vector<uint8_t>>;
    // Pinned host bytes (sycl::malloc_host in the stage queue's context): resize() keeps the allocation when it is big enough,
    // false when the allocation failed (data() null then).
    class PinnedBytes {
    public:
        explicit PinnedBytes(sycl::queue* q = nullptr) : q_(q) {}
        ~PinnedBytes() { release(); }
        PinnedBytes(const PinnedBytes&) = delete;
        PinnedBytes& operator=(const PinnedBytes&) = delete;
        PinnedBytes(PinnedBytes&& o) noexcept : q_(o.q_), p_(o.p_), n_(o.n_), cap_(o.cap_) { o.p_ = nullptr; o.n_ = o.cap_ = 0; }
        PinnedBytes& operator=(PinnedBytes&& o) noexcept {
            if (this != &o) { release(); q_ = o.q_; p_ = o.p_; n_ = o.n_; cap_ = o.cap_; o.p_ = nullptr; o.n_ = o.cap_ = 0; }
            return *this;
        }
        void bind(sycl::queue* q) { if (q != q_) { release(); q_ = q; } }
        bool resize(size_t n) {
            if (n > cap_) {
                release();
                if (!q_) return false;
                p_ = static_cast<uint8_t*>(sycl::malloc_host(n, *q_));
                if (!p_) return false;
                cap_ = n;
            }
            n_ = n;
            return true;
        }
        uint8_t*       data() noexcept { return p_; }
        const uint8_t* data() const noexcept { return p_; }
        size_t size() const noexcept { return n_; }
        size_t capacity() const noexcept { return cap_; }
        bool   empty() const noexcept { return n_ == 0; }
        void   release() noexcept { if (p_ && q_) sycl::free(p_, *q_); p_ = nullptr; n_ = cap_ = 0; }
    private:
        sycl::queue* q_ = nullptr;
        uint8_t* p_ = nullptr;
        size_t n_ = 0, cap_ = 0;
    };
    using PinnedSlotState = SlotStateT<PinnedBytes>;
    template <class Buf> std::string stash_slot(SlotStateT<Buf>& s, uint32_t depth);
    template <class Buf> std::string unstash_slot(const SlotStateT<Buf>& s);

    std::string forward_range(const int32_t* tokens_host, uint32_t T,
                              uint32_t start_pos, const float* wide_in_host,
                              float* wide_out_host, sycl::half* logits_out,
                              bool wide_in_device = false);

    // -- P4 B17: row batching over request lanes (~/ds41_work/p60/b17) ------
    // forward_rows: ONE pass over this stage's blocks for G 1-row steps of G distinct lanes (2..rows_max(); lanes[i] at
    // position pos[i] > 0, token ids[i]). Row i is meant to be bit-identical to lanes[i]'s forward_range(T = 1) step
    // (ie-q4e-rows-test --exact gates it): the shared work runs once over the G rows with the T == 1 kernels' row-exact
    // twins -- int-dot GEMVs through gemv_q8_0_soa_q8_batched, F16 GEMVs through gemv_fp16_rows in <= 8-row chunks, the
    // HC mixes in <= 4-row chunks (qwen4_hc_mix_v2 changes its grid above 4 rows), the grouped MoE body over the rows'
    // expert union, the head as one batched GEMV -- and the lane state (conv, DeltaNet recurrence, PLE, the indexer caches,
    // attention / the QSA chain, KV lengths) runs per row at T = 1 on that lane's own buffers. select_lane is never called:
    // the live lane stays live. Stage A (layer_lo 0) writes wide_out_host [G, hc, H]; the tail stage reads wide_in_host and
    // leaves row i's logits at rows_logits() + i * vocab. The caller checks rows_off_reason() once (the route must be the
    // default T == 1 decode route); a lane with vision staging is refused (--parallel > 1 takes no images).
    static constexpr uint32_t kMaxRows = 16;
    std::string forward_rows(const uint32_t* lanes, const int32_t* ids, const uint32_t* pos, uint32_t G,
                             const float* wide_in_host, float* wide_out_host);
    std::string rows_off_reason() const;   // "" = forward_rows serves this stage
    uint32_t    rows_max() const noexcept; // the most rows a group may carry here (the expert cache holds their union)
    sycl::half* rows_logits() const noexcept { return rows_logits_; }   // tail stage, lanes > 1: [kMaxRows, vocab]
    // Vision (docs/qwen4/16_vision_port.md §4). set_vision stages merged ViT
    // rows (f32 [n_rows, hidden], block-major) that overwrite the embed-gather
    // rows at absolute positions [t0, t0+n_rows) on the head stage. set_mrope
    // stages the 3-stream interleaved M-RoPE table for the prompt: pos3 is
    // [3, n_total] stream-major (T,H,W); positions >= n_total (decode
    // continuation) rope at (pos + delta) on all streams, while d_pos_ / the
    // QSA masking positions stay LINEAR token indices. Both persist across
    // forward calls until reset_state(). Not supported with the MTP head.
    std::string set_vision(const float* rows_f32, uint32_t t0, uint32_t n_rows);
    void        set_mrope(const int32_t* pos3, uint32_t n_total, int32_t delta);
    // Drop staged vision/mrope WITHOUT touching KV/DeltaNet state — the
    // prompt-cache restore path (which skips the pos==0 reset) calls this so a
    // previous request's staging can never leak into the current one.
    void        clear_vision() {
        vis_spans_.clear(); vis_rows_.clear();
        mrope_n_ = 0; mrope_delta_ = 0;
    }
    void        reset_state();
    sycl::half* logits() const noexcept { return logits_; }
    sycl::queue& queue() const { return alloc_->queue(); }
    // P2P interstage handoff (IE_P2P): when a peer pointer is set, a
    // wide-out forward_range PUSHES wide_ straight into the next stage's
    // wide_ from THIS device's queue (the verified direction on this
    // fabric — peer reads are broken) instead of bouncing through
    // wide_out_host. Requires both models' allocators in ONE shared
    // context with peer access enabled (gpu_p2p_shared_context).
    float* wide_device() noexcept { return wide_; }
    void   set_wide_peer(float* peer_wide_dev) noexcept { wide_peer_ = peer_wide_dev; }
    // P2P-pipelined prefill double banks. Bank 0 is the original wide_; bank 1
    // is allocated on demand. Producer alternates set_wide_peer(peer->
    // wide_bank(k & 1)) per chunk while the consumer calls use_wide_bank(k & 1)
    // before its forward — chunk k+1's push then never clobbers chunk k's
    // in-flight read (the single-buffer hazard that forced the host bounce).
    std::string alloc_wide_bank2();
    float* wide_bank(uint32_t idx) noexcept { return idx ? wide_alt_ : wide_bank0_; }
    void   use_wide_bank(uint32_t idx) noexcept { wide_ = wide_bank(idx); }
    uint32_t max_chunk() const noexcept { return max_chunk_; }

    // -- MTP draft head (speculative decode; tensors from mtp-head.gguf,
    // fetched from the HF checkpoint — the UD GGUF ships without them) ------
    struct Mtp {
        bool loaded = false;
        // fusion front-end
        float*      pre_fc_norm_hidden = nullptr;   // [10240] grouped gamma (+1 folded)
        float*      pre_fc_norm_embed  = nullptr;   // [2560]
        sycl::half* fc_hidden = nullptr;            // [2560 -> 2560] (transposed [K,N])
        sycl::half* fc_embed  = nullptr;            // [2560 -> 2560]
        // one full QSA decoder layer, engine-shaped (reuses run_block kernels)
        Qwen4ExpLayer lw;
        // final mixer (GR read, no inject)
        float*      out_hc_norm = nullptr;
        sycl::half* out_hc_up = nullptr, *out_hc_down = nullptr;
        // draft-layer state
        KvCache  kv;                    // 1 full-attn layer
        sycl::half* idx_kcache = nullptr;
        float*      blk_keys   = nullptr;
        uint32_t    blk_done   = 0;
    };
    // Binds + uploads the MTP head (call after load(), before init_runtime()
    // so the adaptive expert cache budgets around it). Expert bank goes
    // device-resident F16 (~4.7 GiB).
    // main_g (optional): tail-of-pipeline stages don't load token_embd, but
    // the MTP embed path needs it — pass the MAIN model's reader to pull it.
    std::string load_mtp(const GgufReader& mtp_g,
                         const GgufReader* main_g = nullptr);
    bool mtp_loaded() const noexcept { return mtp_.loaded; }
    // Ingest the last forward chunk into the MTP layer's context (call after
    // forward(); uses the chunk's final wide rows still in wide_). Position i
    // pairs (wide_i, token_{i+1}); the chunk's last position waits for the
    // next chunk's first token via a 1-row carry.
    std::string mtp_ingest(const int32_t* tokens_host, uint32_t T, uint32_t start_pos);
    // Draft K tokens greedily from the current state (after a forward whose
    // sampled next token is t_next at position pos). Fills draft[0..K).
    // pick (2026-10-22, sampled rounds): called with the head's logits row (device, [vocab], this stage's queue) for
    // draft k instead of the argmax; returns the drafted token (< 0 = failed). It must not free or keep the row.
    // A pick returning -2 stops the draft before that row (a confidence gate); *n_drafted = the rows drafted (K without).
    std::string mtp_draft(int32_t t_next, uint32_t pos, uint32_t K, int32_t* draft,
                          const std::function<int32_t(sycl::half*, uint32_t)>* pick = nullptr, uint32_t* n_drafted = nullptr);
    // P4 B63: the main state was rewound (a restart, a rollback): the head's one-row carry is no longer the row before
    // the next ingest. Its KV and indexer rows are positional and rewind themselves at the next ingest.
    void mtp_rewind() noexcept { mtp_have_carry_ = false; }
    // 2026-10-23: the head's per-sequence state (its KV, its indexer caches, the carry) is PER LANE, swapped by
    // select_lane like the rest of a lane's state and allocated by lane_ensure. mtp_lane_ready: the live lane has it.
    bool     mtp_lane_ready() const noexcept { return mtp_.loaded && mtp_.kv.ready(); }
    uint64_t mtp_lane_bytes(uint32_t ctx) const noexcept;   // one lane's head state at `ctx` positions
    // A rows group's row `row` (forward_rows left its final wide row at wide_ + row * hc * H) as a T = 1 step of the live
    // lane's head record: the carry pairs with `token`, then that row is the carry at `pos`.
    std::string mtp_ingest_row(int32_t token, uint32_t pos, uint32_t row);
    // Logits for EVERY row of the last forward (verify step): mixed_ still
    // holds all T final-merge rows. out: device [T, vocab] f16.
    std::string logits_rows(uint32_t T, sycl::half* out);

    // -- prompt-prefix snapshot (agent multi-turn TTFT) ---------------------
    // The DeltaNet/PLE recurrences cannot rewind, so prefix reuse = snapshot
    // the recurrent state at a chosen depth and restore it when the next
    // prompt extends that prefix (KV + QSA idx caches are position-indexed
    // and stay in place; only depth markers rewind). Cost: ~115 MB D2D per
    // direction. One snapshot slot (the growing-conversation agent pattern).
    std::string snapshot(uint32_t depth);
    bool        has_snapshot() const noexcept { return snap_depth_ > 0; }
    uint32_t    snapshot_depth() const noexcept { return snap_depth_; }
    std::string restore();     // rewinds to snapshot_depth()
    void        drop_snapshot() noexcept { snap_depth_ = 0; }
    // P4 B56: a second slot with the same contents, for a prompt-lookup round's rollback (the engine's look step): the
    // state before the round at `depth`; look_restore() rewinds to it. Independent of the prompt cache's slot above.
    std::string look_snapshot(uint32_t depth);
    std::string look_restore();
    // P4 B62: the same contents kept in pinned HOST memory (no VRAM: this model's cards are full of expert cache), for
    // the engine's in-place restart points: state_save copies the recurrent state at `depth` out, state_restore puts it
    // back and sets the KV depth markers (the KV and the QSA indexer rows below stay in place).
    struct StateCopy {
        PinnedBytes dn_state, dn_conv, ple_conv;
        PleHistory hist{};
        std::vector<uint32_t> blk_done;
        uint32_t depth = 0;
    };
    std::string state_save(StateCopy& c, uint32_t depth);
    std::string state_restore(const StateCopy& c);

    // -- spec-verify mode ---------------------------------------------------
    // While on, forward() with T in [2,16] computes every row with kernels
    // BIT-IDENTICAL to T sequential T=1 decode steps (per-row gemv leaves,
    // decode attention looped per row, decode MoE routing/experts per row).
    // Required for lossless speculative decode: the verify batch IS the
    // greedy reference chain. Prefill batches are unaffected.
    // Such a forward also checkpoints the DeltaNet/PLE recurrent state AFTER
    // every row; commit_verify(n) then adopts the state as of row n-1 (the
    // accepted prefix) — no snapshot/restore/replay forward needed.
    void set_spec_verify(bool on) noexcept { spec_verify_ = on; }
    std::string commit_verify(uint32_t n_commit);

    // Replicated multi-GPU topologies: reuse `d`'s prepared bank views
    // (pinned host USM, legal across a shared-context fleet) instead of
    // pinning a second ~66 GB copy. Call BEFORE init_runtime; the donor
    // must already be initialized and outlive this instance.
    void set_bank_donor(const Qwen4ExpModel* d) noexcept { bank_donor_ = d; }

    // -- verify-only expert parallelism (replicated topology) ---------------
    // This instance computes verify-MoE cells ONLY for experts in [lo, hi);
    // after its cells land, `sync(L)` runs (the driver exchanges peer cells
    // into verify_cells() before the ordered reduce). Reference/T=1 lanes are
    // untouched (fully replicated) — cross-card determinism of identical
    // kernels on identical replicated inputs keeps spec lossless.
    void set_tp_experts(uint32_t e_lo, uint32_t e_hi,
                        std::function<void(uint32_t)> sync) {
        tp_e_lo_ = e_lo; tp_e_hi_ = e_hi; tp_sync_ = std::move(sync);
    }
    sycl::half* verify_cells() noexcept { return moe_yT_; }
    // Per-cell ownership for the current verify layer (1 = computed here),
    // [T*NU] entries, filled before tp_sync_ runs. Driver-readable.
    std::vector<uint8_t> tp_cell_owner_;

    // Oracle parity hooks: stage outputs copied to HOST buffers when set
    // (each [T, hidden] F16). Used only by the parity gate.
    struct ParityCapture {
        sycl::half* mixed_attn = nullptr;  // post hc_attn mix (block input)
        sycl::half* mixer_out  = nullptr;  // DeltaNet/attention out, pre-combine
        sycl::half* mixed_ffn  = nullptr;  // post hc_ffn mix (MoE input)
        sycl::half* moe_out    = nullptr;  // MoE out, pre-combine
    };
    // Run block L THROUGH THE REAL forward path on an injected wide residual
    // state (host fp32 [T, 4, hidden]) at positions [0, T). Caller must
    // reset_state() first — the oracle runs layers with fresh caches. Writes
    // the post-block wide state to wide_out_host (same shape); tokens_host is
    // required for the PLE block (hash inputs), ignored elsewhere.
    std::string run_block_parity(uint32_t L, const float* wide_in_host, uint32_t T,
                                 const int32_t* tokens_host, float* wide_out_host,
                                 ParityCapture* cap = nullptr);

    // Per-tensor placement rows for the load report/audit tool.
    struct PlacementRow { std::string name; const char* where; const char* dt; uint64_t bytes; };
    const std::vector<PlacementRow>& placement() const noexcept { return placement_; }

private:
    void free_all();
    std::string prepare_bank_views();
    void run_block(uint32_t L, uint32_t T, uint32_t start_pos,
                   const int32_t* tokens_host, ParityCapture* cap);

    DeviceAllocator*   alloc_ = nullptr;
    Qwen4ExpConfig     cfg_{};
    std::vector<Qwen4ExpLayer> layers_;
    std::vector<void*> owned_;
    std::deque<GgufTensorInfo> tensor_views_;   // the halves of merged tensors (qwen4exp_split_merged); stable addresses
    // (2026-11-08) a fused ffn_gate_up_exps bank's halves: view -> (the fused tensor, 0 = gate / 1 = up). The view's data is
    // the fused base and NOT contiguous per expert -- prepare_bank_views splits it while it copies the bank to pinned host.
    std::unordered_map<const GgufTensorInfo*, std::pair<const GgufTensorInfo*, uint32_t>> fused_half_;
    // The 8-bit HC weights of each mixing site, keyed by the site's F16 down matrix (built at load; empty = F16 everywhere).
    std::unordered_map<const void*, Qwen4HcQ8> hc8_;
    const Qwen4HcQ8* hc8_for(const sycl::half* down) const {
        if (hc8_.empty() || !down) return nullptr;
        const auto it = hc8_.find(down);
        return it == hc8_.end() ? nullptr : &it->second;
    }
    uint64_t dev_bytes_  = 0;
    uint64_t host_bytes_ = 0;
    std::vector<PlacementRow> placement_;

    // Host F16 fallback storage for non-fast-path banks (kept alive here).
    std::vector<std::vector<sycl::half>> f16_banks_;

    // Runtime state.
    KvCache       kv_;
    DeltaNetState dn_;
    std::vector<int32_t> full_idx_, lin_idx_;   // layer -> cache-local index
    uint32_t max_ctx_ = 0, max_chunk_ = 0;
    // P4 B49: full_attention_prefill_gemm's scratch (stages with a full-attention layer; allocated with the workspaces,
    // before the expert cache is sized) and the largest context its masked form is used at.
    AttnGemmScratch ag_;
    uint32_t ag_maxctx_ = 0;
    uint32_t layer_lo_ = 0, layer_hi_ = 0;      // owned block range [lo, hi)
    uint32_t hc_xn_layer_ = UINT32_MAX, hc_xn_T_ = 0;   // xn_ws_ holds block hc_xn_layer_'s attention-site normed state for
                                                     // hc_xn_T_ rows (written by the previous block's combine+norm)
    // Snapshot storage (device): DeltaNet recurrent+conv state, PLE conv
    // state; host: PLE history, per-layer QSA block counters, KV lengths.
    float*      snap_dn_state_ = nullptr;
    sycl::half* snap_dn_conv_  = nullptr;
    float*      snap_ple_conv_ = nullptr;
    PleHistory  snap_ple_hist_{};
    std::vector<uint32_t> snap_blk_done_;
    uint32_t    snap_depth_ = 0;
    std::vector<int32_t> blkpos3_host_;     // P4 B62: the indexer's block-key positions with an image staged
    int32_t*    d_blkpos3_ = nullptr;       //   [3, blocks of one call] on this stage's card
    size_t      blkpos3_cap_ = 0;
    float*      look_dn_state_ = nullptr;   // P4 B56: look_snapshot's slot
    sycl::half* look_dn_conv_  = nullptr;
    float*      look_ple_conv_ = nullptr;
    PleHistory  look_ple_hist_{};
    std::vector<uint32_t> look_blk_done_;
    uint32_t    look_depth_ = 0;
    bool        look_have_ = false;
    bool        spec_verify_ = false;
    // run_block() is void; a block-level fault (e.g. verify expert union >
    // cache slots) latches here and forward_range()/run_block_parity()
    // surface it instead of computing on corrupt slots.
    std::string block_err_;
    const Qwen4ExpModel* bank_donor_ = nullptr;
    uint32_t tp_e_lo_ = 0, tp_e_hi_ = 0xFFFFFFFFu;
    std::function<void(uint32_t)> tp_sync_;
    // spec-verify per-position state checkpoints ([slab t] = state after
    // consuming verify row t); lazily sized to the largest verify T seen.
    float*      vck_dn_state_ = nullptr;   // [cap, n_lin * se] f32
    sycl::half* vck_dn_conv_  = nullptr;   // [cap, n_lin * ce] f16
    float*      vck_ple_conv_ = nullptr;   // [cap, kPleStateRows * kPleSI] f32
    PleHistory  vck_ple_hist_[16] = {};
    uint32_t    vck_cap_ = 0, vck_T_ = 0, vck_pos_ = 0;
    uint32_t    vck_base_ = 0;   // slab offset: a verify forward that EXTENDS
                                 // the previous one (start == pos+T) appends
                                 // its checkpoints, so a T=1 row-0 pass (run
                                 // concurrently with the draft on the other
                                 // card) plus a T=K tail commit uniformly.
    Mtp mtp_{};
    // MTP scratch: fused wide input, boundary carry, embed rows.
    float*      mtp_wide_ = nullptr;      // [MT, 4, 2560]
    sycl::half* mtp_x16_  = nullptr;      // [MT, 4, 2560] normed wide, f16
    sycl::half* mtp_e16_  = nullptr;      // [MT, 2560] normed embed rows
    float*      mtp_carry_ = nullptr;     // [4, 2560] prev chunk's last wide row
    uint32_t    mtp_carry_pos_ = 0;
    bool        mtp_have_carry_ = false;
    // kv_only: stop after the attention half (the head's K/V, indexer keys and block keys are written; the FFN output
    // is not): what mtp_ingest needs. mtp_draft reads only the carry row, never an ingested row's output.
    std::string mtp_layer_fwd(uint32_t T, uint32_t start_pos, bool kv_only = false);
    PleHistory ple_hist_{};
    float*   ple_conv_state_ = nullptr;   // [9, 10240] f32
    float*   ple_ws_ = nullptr;
    // Workspaces (device USM; sized for max_chunk_ = MT tokens).
    int32_t* d_tokens_ = nullptr;         // [MT]
    int32_t* d_pos_    = nullptr;         // [MT]
    int32_t* d_rpos_   = nullptr;         // [kMaxRows] a rows group's rope positions (2026-10-23: a lane with images: + its delta)
    int32_t* d_pos3_   = nullptr;         // [3, MT] imrope T/H/W streams (vision)
    sycl::half* emb_ = nullptr;           // [MT, H]
    // Vision splice + M-RoPE staging (set_vision / set_mrope; reset_state
    // clears). set_vision APPENDS a span — multi-image prompts call it once
    // per <|image_pad|> run, rows concatenated in call order.
    struct VisSpan { uint32_t t0, n, row0; };
    std::vector<VisSpan> vis_spans_;
    std::vector<sycl::half> vis_rows_;    // concat [sum n, H] f16
    std::vector<int32_t> mrope3_;         // [3, mrope_n_] host
    uint32_t mrope_n_ = 0;
    int32_t  mrope_delta_ = 0;
    float*   wide_  = nullptr;            // [MT, 4, H]
    float*   wide_peer_ = nullptr;        // next stage's wide_ (P2P push)
    float*   wide_bank0_ = nullptr;       // init_runtime's wide_ (bank 0)
    float*   wide_alt_  = nullptr;        // bank 1 (alloc_wide_bank2)
    float*   xn_ws_ = nullptr;            // [MT, 4H]
    float*   lo_ws_ = nullptr;            // [MT, r]
    sycl::half* hc_x16_  = nullptr;       // prefill HC mix: F16 xn [MT, 4H]
    sycl::half* hc_lo16_ = nullptr;       // prefill HC mix: F16 lo [MT, r]
    sycl::half* mixed_ = nullptr;         // [MT, H]
    float*   inj_   = nullptr;            // [MT, 4]
    sycl::half* blockout_ = nullptr;      // [MT, H]
    sycl::half* dn_qkv_ = nullptr;        // [MT, 10240]
    sycl::half* dn_conv_ = nullptr;       // [MT, 10240]
    float *dn_qpre_ = nullptr, *dn_kpre_ = nullptr, *dn_vpre_ = nullptr;
    float *dn_qrep_ = nullptr, *dn_krep_ = nullptr;
    sycl::half *dn_ab64_ = nullptr;       // [MT, 128] alpha|beta padded
    sycl::half *dn_a48_ = nullptr, *dn_b48_ = nullptr;   // [MT, 48]
    float *dn_g_ = nullptr, *dn_beta_ = nullptr;         // [MT, 48]
    float* dn_out_ = nullptr;             // [MT, 6144]
    sycl::half *dn_z_ = nullptr, *dn_gn_ = nullptr;      // [MT, 6144]
    sycl::half *qg_ = nullptr, *aq_ = nullptr, *agate_ = nullptr;  // [MT,12288]/[MT,6144]/[MT,6144]
    sycl::half *ak_ = nullptr, *av_ = nullptr;           // [MT, 512]
    sycl::half* attn_out_ = nullptr;      // [MT, 6144]
    sycl::half* router_out_ = nullptr;    // [512]
    void*    act_q8_ = nullptr;           // q8_1 stream of one [H] row
    sycl::half *moe_g_ = nullptr, *moe_u_ = nullptr, *moe_h_ = nullptr;  // [640]
    sycl::half* moe_y_ = nullptr;         // [H]
    sycl::half *sh_g_ = nullptr, *sh_u_ = nullptr, *sh_h_ = nullptr, *sh_y_ = nullptr, *sh_s_ = nullptr;
    float*   moe_acc_ = nullptr;          // [H] fp32 accumulator
    // MoE VRAM expert cache (perf iteration 2): per layer, C slots each
    // holding one expert's gate|up|down slices in the bank's active repr;
    // host-tracked LRU by expert id. Slices are immutable weight copies, so
    // cache state never affects numerics — only which bytes move over PCIe.
    struct ECache {
        void* base = nullptr;                 // device, C * slot_bytes
        uint64_t gate_off = 0, up_off = 0, down_off = 0, slot_bytes = 0;
        std::vector<int16_t>  slot_of;        // [n_experts] -> slot or -1
        std::vector<int32_t>  expert_in;      // [C] -> expert id or -1
        std::vector<uint64_t> last_use;       // [C] LRU stamps
        std::vector<uint8_t>  prot;           // [C] IE_Q4E_ECACHE_SLRU: 1 = protected (used again since it was loaded)
        uint32_t n_prot = 0;
    };
    // IE_Q4E_ECACHE_SLRU=1 (2026-11-10, OPT-IN experiment; scripts/q4e_cache_sim.py measures what it would miss on a real
    // trace): segmented LRU with what the cache already keeps -- a last-use stamp a slot and one flag. A slot enters on
    // probation; a second use protects it; above (slots - slots / 5) protected slots the least recent one loses the flag.
    // A miss takes the least recent PROBATION slot that this layer's forward has not used (`since`: its picks are being
    // read), and falls back to the LRU rule when there is none. Off (the default): exactly the LRU scan as before. Host
    // routing only (the device routing's settle keeps its own LRU scan, so SLRU turns the device routing off).
    bool ecache_slru_ = false;
    void ecache_use(ECache& ec, uint32_t sl) {   // a use of a resident slot
        if (!ecache_slru_ || ec.prot[sl]) return;
        ec.prot[sl] = 1;
        const uint32_t cap = ecache_slots_ - std::max<uint32_t>(1u, ecache_slots_ / 5u);
        if (++ec.n_prot <= cap) return;
        uint32_t d = UINT32_MAX; uint64_t best = UINT64_MAX;
        for (uint32_t c = 0; c < ecache_slots_; ++c)
            if (ec.prot[c] && c != sl && ec.last_use[c] < best) { best = ec.last_use[c]; d = c; }
        if (d != UINT32_MAX) { ec.prot[d] = 0; --ec.n_prot; }
    }
    uint32_t ecache_victim(ECache& ec, uint64_t since) {
        uint32_t v = 0; uint64_t best = UINT64_MAX; bool found = false;
        if (ecache_slru_)
            for (uint32_t c = 0; c < ecache_slots_; ++c)
                if (!ec.prot[c] && ec.last_use[c] <= since && ec.last_use[c] < best) { best = ec.last_use[c]; v = c; found = true; }
        if (!found)
            for (uint32_t c = 0; c < ecache_slots_; ++c)
                if (ec.last_use[c] < best) { best = ec.last_use[c]; v = c; }
        if (ecache_slru_ && ec.prot[v]) { ec.prot[v] = 0; --ec.n_prot; }
        return v;
    }
    std::vector<ECache> ecache_;
    // 2026-11-08 device routing (option 2 phase 3; default on, IE_Q4E_DEV_ROUTE=0 = off; docs/research/2026-11-08-flashnext-device-routing-design.md):
    // the decode / verify MoE layers route on the device (qwen4_route_jobs_dev) and the grouped pick kernels read through a
    // slot address table -- rows [0, S) the layer's VRAM cache slots, rows [S, S + E) every expert's slices in the pinned host
    // banks (a miss reads its expert over PCIe in place) -- so no layer waits for the host. The host keeps the LRU one forward
    // late: dr_settle (the next forward's start, the queue idle) reads each layer's picks, stamps the hits, and for a miss
    // evicts a victim (its device map entry -1 on q, before any later routing), fills the slot on copyq_ and, once that fill
    // is done, writes the expert's map entry on q behind the fill's event (the engine's cross-queue order for every fill).
    // A host-routed forward (prefill, lanes off this path, a layer whose banks are not all pinned raw) first runs
    // dr_host_path: pending picks settled, q ordered behind copyq_, every fill mapped.
    struct DevRoute {
        bool ok = false;                       // this layer routes on the device
        int16_t* slot_of = nullptr;            // device [E]: the device's map (an expert being filled stays -1)
        const uint8_t** tab = nullptr;         // device [(S + E) * 3] {gate, up, down}
        uint32_t tab_rows = 0;                 // rows allocated (a shrink rebuilds within them)
        int32_t* ids = nullptr;                // device [16 * NU]: the last device routing's experts
        int32_t* h_ids = nullptr;              // pinned host mirror (D2H behind the routing)
        int16_t* h_map = nullptr;              // pinned host [E]: the source of every map write (stable until the next settle)
        uint32_t pend_T = 0;                   // rows whose picks dr_settle has not yet read
        std::vector<uint32_t> fill_e, fill_s;  // fills on copyq_ whose map entry is not yet written
        std::vector<sycl::event> fill_ev;
        std::vector<uint8_t> filling;          // [S] a slot with a fill in flight (never a victim)
        bool dirty = false;                    // the host path changed slot_of: upload it before the next device routing
    };
    std::vector<DevRoute> droute_;             // [n_layers]; empty = off
    std::string dr_init();                     // after init_ecache / ecache_shrink
    void dr_settle();                          // device-routing forward start
    void dr_host_path();                       // host-routed forward start
    void dr_stamp(ECache& ec, uint32_t L, uint32_t sl, uint32_t e);
    void dr_map_layer(DevRoute& d, const ECache& ec, sycl::queue& q);   // this forward: the layer's fills' map entries
    bool dr_choose(bool eligible);             // settle, then: route this forward on the device? (the miss-rate EMA)
    bool dr_fwd_ = false;                      // this forward's decode / verify layers route on the device
    // Adaptive (2026-11-08, gate 40: two cards +5.6 %, one card with a cold cache -28 %): a forward routes on the device
    // only while the decode / verify miss rate's EMA is at most IE_Q4E_DEV_ROUTE_MISS (default 0.02); otherwise on the host,
    // through qwen4_route_host -- the device's numerics bit for bit, so which side routed never changes a token.
    double   dr_miss_ema_ = 1.0;               // start on the host until decode has been measured
    uint64_t dr_h0_ = 0, dr_m0_ = 0;
    bool     dr_last_dv_ = false;              // the last forward was a decode / verify one (its counts feed the EMA)
    uint64_t dr_fwd_dev_ = 0, dr_fwd_host_ = 0;
    uint64_t dr_reads_host_ = 0;               // picks read through host memory (perf counter)
    // 2026-10-22: slots pinned for one prefill pass (IE_Q4E_PF_RING): a hit keeps the pin stamp instead of the clock
    std::vector<uint8_t> pf_pin_mask_;
    uint64_t ecache_clock_ = 0;
    uint32_t ecache_slots_ = 0;
    // IE_Q4E_EXPERT_HIST=<file> (2026-11-07): per-layer expert pick counts over the run (decode, verify, prefill, lanes; not
    // the MTP head's bank), dumped at free_all() with the share of picks the cache's slot count of most-used experts covers.
    // The prefill floor is the expert bank streaming over PCIe; this measures whether a profile-ranked pin set (the DS4.1
    // ranking idea) could keep the cache warm. Empty = off. Counts are relaxed atomics (the prefill routes on worker threads).
    std::vector<uint64_t> expert_hist_;
    // IE_Q4E_EXPERT_PINS=<that histogram file> (2026-11-08): the IE_Q4E_PIN_FRAC (default 0.5) x slots most-used experts of
    // every layer are pinned -- once resident their slot's last_use sits at UINT64_MAX - 2, below the prefetch ring's pins
    // and above every LRU stamp, so eviction never picks them while an unpinned slot exists. Residency only: the numerics are
    // the same with or without pins (the gate is PPL bit-identity). [n_layers][n_experts] flags; empty = off.
    std::vector<uint8_t> expert_pin_;
    void load_expert_pins(const char* path);
    void hist_add(uint32_t L, const std::vector<std::pair<uint32_t, float>>& picks) noexcept {
        if (expert_hist_.empty()) return;
        uint64_t* h = expert_hist_.data() + uint64_t(L) * cfg_.n_experts;
        for (const auto& pk : picks) __atomic_fetch_add(&h[pk.first], uint64_t(1), __ATOMIC_RELAXED);
    }
    // P4 B49: slots a layer can really use -- ecache_slots_ minus the most slots any layer of this stage lost to the
    // VRAM page-alias self-test (init_runtime). A quarantined slot keeps last_use = UINT64_MAX, so no victim scan
    // takes it; the wave size, the union checks and the rows group bound use this count.
    uint32_t ecache_usable_ = 0;
    uint64_t ecache_lanes_total_ = 0;      // the extra lanes' bytes init_runtime took before the cache (init_ecache adds them back)
    bool     ecache_deferred_ = false;     // init_ecache runs after init_runtime's workspaces (no workspace estimate twice)
    // 2026-11-02 (GitHub issue 3): every expert upload staged through a ring of pinned host entries, one DMA a slot,
    // instead of a copy straight from the file mapping (the copy engine reads a pageable mapping through the driver's
    // page pinning, which faulted on the reporter's box under page-cache pressure: bcs -ENOENT). An entry is reused
    // once the DMA that read it is done (its event). OPT-IN: IE_Q4E_PINNED_UPLOADS=1 (measured 2026-11-02 at the owner's
    // launch: decode 14-23 % slower, the first token 47 % later, concurrent requests 29-74 % longer than the direct copies:
    // a 9.4 MiB CPU copy per miss); IE_Q4E_UPLOAD_RING=N entries (default 32). One thread uploads per stage object (the
    // stage's own), so the ring needs no lock.
    std::vector<uint8_t*>    up_ring_;
    std::vector<sycl::event> up_ev_;
    size_t                   up_next_ = 0;
    uint64_t                 up_entry_bytes_ = 0;
    // Prefill expert-upload prefetch queue (in-order, same device/context as
    // compute): with half-cache waves, wave i+1's slot refills overlap wave
    // i's kernels — see the wave loop's eviction-safety argument.
    std::unique_ptr<sycl::queue> copyq_;
public:
    uint64_t ecache_hits = 0, ecache_misses = 0;   // perf counters (host)
    // IE_Q4E_FWD_STATS=1 (2026-11-10): per stage, the forwards by kind and row count -- how many, their wall time, their
    // expert accesses and misses -- printed when the model is freed. The serving-side measurement of what a --spec verify
    // row costs against a plain step (the kernel profiler runs one card only). kind 0 = a plain forward, 1 = spec-verify,
    // 2 = lane rows; row counts above 8 (prompt reading) share the last column.
    struct FwdStat { uint64_t n = 0, picks = 0, miss = 0, evict = 0; double ms = 0, fill_ms = 0; };
    uint64_t ecache_evictions = 0;   // misses that threw a resident out (the others filled a free slot)
    double t_fill_host = 0;   // host seconds inside the miss fills' submissions (IE_Q4E_FWD_STATS)
    FwdStat fwd_stat_[3][10];
    bool    fwd_stats_on_ = false;
    // IE_Q4E_PREFILL_STATS=1: grouped-prefill counters, logged per forward with position and wall time.
    // Bytes are submitted expert H2D payload, not measured PCIe traffic; no event profiling or extra waits.
    struct PrefillStat {
        uint64_t layers = 0, jobs = 0, resident = 0, uploads = 0, bytes = 0;
        uint64_t waves = 0, mixed_waves = 0, resident_at_fence = 0;
    };
    PrefillStat prefill_stat_;
    bool prefill_stats_on_ = false;
    void fwd_stat_add(uint32_t kind, uint32_t rows, double ms, uint64_t picks, uint64_t miss, double fill_ms = 0, uint64_t evict = 0) noexcept {
        FwdStat& f = fwd_stat_[kind < 3 ? kind : 0][rows <= 8 ? rows : 9];
        ++f.n; f.ms += ms; f.picks += picks; f.miss += miss; f.fill_ms += fill_ms; f.evict += evict;
    }
    // IE_Q4E_PICK_TRACE=<prefix> (2026-11-10): every host-routed expert access as a uint32 ((layer << 16) | expert) appended
    // to <prefix>.layers<lo>-<hi>.u32, in order, each layer's forward opened by a marker (bit 31 | layer << 16 | rows) -- the input of scripts/q4e_cache_sim.py (what another eviction policy or
    // slot count would miss on real traffic). Run with IE_Q4E_DEV_ROUTE=0 so every forward routes on the host.
    std::FILE* pick_trace_ = nullptr;
    void trace_mark(uint32_t L, uint32_t rows) {   // a layer's forward begins: bit 31, the layer, the rows (<= 16: decode / verify)
        if (!pick_trace_) return;
        const uint32_t r = 0x80000000u | (L << 16) | (rows < 0xFFFFu ? rows : 0xFFFFu);
        std::fwrite(&r, sizeof r, 1, pick_trace_);
    }
    void trace_pick(uint32_t L, uint32_t e) {
        if (!pick_trace_) return;
        const uint32_t r = (L << 16) | (e & 0xFFFFu);
        std::fwrite(&r, sizeof r, 1, pick_trace_);
    }
    uint64_t dr_host_reads() const noexcept { return dr_reads_host_; }   // device routing: picks read from the pinned bank
    // Decode router-sync breakdown (grouped T=1 path): time blocked in the
    // per-layer logits D2H .wait() vs host routing + job build + H2D submit.
    double t_route_wait = 0, t_route_host = 0, t_moe_submit = 0;
    // IE_Q4E_MTP_STATS=1: a draft step of the MTP head in three parts (the queue is drained at each boundary, only when on)
    double t_mtp_pre = 0, t_mtp_layer = 0, t_mtp_head = 0; uint64_t n_mtp_steps = 0;
private:
    sycl::half* e16_ = nullptr;           // [MT, H] PLE embedding f16
    sycl::half *ple_key_out_ = nullptr, *ple_v_out_ = nullptr;  // [MT,10240]/[MT,H]
    sycl::half* logits_ = nullptr;        // [vocab]
    // Prefill batching (T>1): fp32 GEMM C scratch + expert-major MoE buffers.
    float*      gemm_c_    = nullptr;     // [MT, 12288] fp32
    sycl::half* router_all_ = nullptr;    // [MT, 512]
    void*       act_q8T_   = nullptr;     // [MT] q8_1 streams of H
    sycl::half* dq_ws_     = nullptr;     // T>16 dense-Q8 dequant scratch
                                          // (largest dense mat, gemv layout)
    float*      moe_accT_  = nullptr;     // [MT, H] fp32
    sycl::half *moe_gT_ = nullptr, *moe_uT_ = nullptr, *moe_hT_ = nullptr;  // [MT, EF]
    sycl::half* moe_yT_    = nullptr;     // [MT, H]
    float*      moe_rsum_  = nullptr;     // [PICKS+16, EF/32] dpas-down rowsums
    int32_t*    moe_tok_idx_ = nullptr;   // [MT * top_k] device
    float*      moe_tok_w_   = nullptr;   // [MT * top_k] device
    // Pinned host staging (sycl::malloc_host): pageable-vector H2D staged a
    // bounce copy at EVERY per-layer submit — measured inside the 6-8 ms/token
    // decode moe-submit bubble (2026-08-31). Same indexing as the old vectors.
    int32_t* h_tok_idx_ = nullptr;
    float*   h_tok_w_   = nullptr;
    sycl::half* h_router16_ = nullptr;    // pinned router-logits D2H target
    float*      qsa_scoresT_  = nullptr;  // chunk-batched QSA [MT, max_ctx/4]
    int32_t*    qsa_blk_selT_ = nullptr;  // [MT, top_k/4]
    int32_t*    qsa_selT_     = nullptr;  // [MT, sel_cap]
    int32_t*    qsa_nselT_    = nullptr;  // [MT]
    float*      qsa_partG_    = nullptr;  // fused-attend group scratch [64,nq,16,hd+2]
    void*       act_q8s_  = nullptr;      // block_q8_1s decode activation
    void*       act_q8sT_ = nullptr;      // [MT rows] _1s activations
    void*       xg_q8s_   = nullptr;      // gathered _1s mega rows
    int32_t*    moe_tiles_ = nullptr;     // grouped prefill tile jobs [J x 4]
    int32_t*    moe_cells_ = nullptr;     // per-token pick cells + nk tail
    std::vector<int32_t> h_tiles_, h_cells_;
    void*       xg_q8_     = nullptr;     // [MT] gathered q8 streams
    sycl::half* xg16_      = nullptr;     // [MT, H] gathered f16 rows
    sycl::half* sgateT_    = nullptr;     // [MT] batched shexp scalar gates

    // -- QSA indexer state (12 full-attn layers; spec docs/qwen4/10_*.md) ----
    // Raw indexer keys are cached UN-normed/UN-roped; complete blocks of 4 are
    // pooled(mean,fp32)+normed+roped ONCE into blk_keys_ (immutable after) —
    // the incremental improvement over the reference's per-step re-pool.
    sycl::half* idx_kcache_ = nullptr;    // [n_full, max_ctx, 128] raw keys
    float*      blk_keys_   = nullptr;    // [n_full, max_ctx/4, 128] pooled+normed+roped
    std::vector<uint32_t> blk_done_;      // per full layer: blocks materialized
    sycl::half* idx_q_ = nullptr;         // [MT, 4, 128] roped indexer queries
    sycl::half* idx_kraw_ = nullptr;      // [MT, 128] this chunk's raw keys
    float*      qsa_scores_ = nullptr;    // [max_ctx/4] one query's block scores
    int32_t*    qsa_sel_ = nullptr;       // [sel_cap] selected token positions
    int32_t*    qsa_blk_sel_ = nullptr;   // [512] top-k block ids (device)
    int32_t*    qsa_nsel_ = nullptr;      // [1] device-side selection count
    float*      qsa_part_ = nullptr;      // [n_q, 16, hd+2] split-K partials
    sycl::half *qsa_gk_ = nullptr, *qsa_gv_ = nullptr;  // gathered KV [2, sel_cap, 256]
    uint32_t    qsa_sel_cap_ = 0;

    // P4 B8 request lanes: the parked state of every lane; the slot of the live lane holds an empty placeholder (its
    // state is in the live members). Empty with one lane. The workspaces stay sized by lane 0's context, which every
    // lane's context is at most (max_ctx_ is the live lane's: it strides the KV and the indexer caches).
    struct LaneState {
        KvCache       kv;
        DeltaNetState dn;
        sycl::half*   idx_kcache = nullptr;
        float*        blk_keys = nullptr;
        std::vector<uint32_t> blk_done;
        float*        ple_conv_state = nullptr;
        PleHistory    ple_hist{};
        float*        snap_dn_state = nullptr;
        sycl::half*   snap_dn_conv = nullptr;
        float*        snap_ple_conv = nullptr;
        PleHistory    snap_ple_hist{};
        std::vector<uint32_t> snap_blk_done;
        uint32_t      snap_depth = 0;
        std::vector<VisSpan>    vis_spans;
        std::vector<sycl::half> vis_rows;
        std::vector<int32_t>    mrope3;
        uint32_t      mrope_n = 0;
        int32_t       mrope_delta = 0;
        uint32_t      max_ctx = 0;
        // 2026-10-23: the lane's MTP head state (lazy), swapped with mtp_.kv / idx_kcache / blk_keys / blk_done and the carry
        KvCache       mtp_kv;
        sycl::half*   mtp_idx_kcache = nullptr;
        float*        mtp_blk_keys = nullptr;
        uint32_t      mtp_blk_done = 0;
        float*        mtp_carry = nullptr;
        uint32_t      mtp_carry_pos = 0;
        bool          mtp_have_carry = false;
    };
    void swap_live(LaneState& s) noexcept;
    std::vector<LaneState> lanes_;
    uint32_t lane_ = 0;
    uint64_t lane_bytes_ = 0;
    // 2026-10-23: lazy lanes (lane_ensure)
    std::vector<uint8_t> lane_ready_;        // [lane] its state is allocated (lane 0 always)
    bool     lanes_lazy_ = false;
    uint32_t lane_slots_ = 0, mtp_lane0_slots_ = 0;   // slots a layer a wake gives back: an extra lane / lane 0's head state
    // 2026-11-10 (evening): ELASTIC CONTEXT on lane 0 (set_ctx_elastic before init_runtime; IE_Q4E_ELASTIC_CTX=0 = off).
    // Lane 0 is the whole --ctx lane: at ctx 262000 its KV, indexer caches and score workspace are ~3 GiB a card (plus the
    // draft head's on the tail), allocated whole while the owner's median prompt is 119K tokens and half of his decoded
    // tokens sit below 75K. With this on, lane 0's buffers hold `max_ctx_` tokens (kElasticInit at the load) and
    // ctx_reserve grows them -- content saved to system RAM, the slots taken from the expert cache (ecache_shrink),
    // reallocated at the new stride, content restored -- in the lanes' serial turn before a request's read. The cache
    // gets what the conversation does not use yet. ctx_limit_ = the admitted context (what lane_ctx(0) reports).
    static constexpr uint32_t kElasticInit = 16384, kElasticStep = 32768;
    uint64_t late_reserve_ = 0;
    bool     ctx_elastic_ = false;
    uint32_t ctx_limit_ = 0;      // 0 = not elastic
    uint32_t ctx_nf_ = 0;         // full-attention layers of this stage (the KV's layer count)
    uint32_t ws_ctx_ = 0;         // the context the score workspaces (qsa_scores_ / qsa_scoresT_) hold
    uint64_t sum_slot_ = 0;       // bytes of one expert slot over this stage's layers
    uint64_t ctx_bytes(uint32_t ctx, bool with_head) const noexcept;
    uint32_t ctx_grow_slots() const noexcept;   // slots a layer lane 0's growth to the limit will still take
public:
    // 2026-11-10 (evening): memory this stage's card will take AFTER the cache is sized and that the loader knows of (the
    // vision tower's encode scratch): added to the cache's reserve. Call before init_runtime / init_ecache.
    void set_late_reserve(uint64_t bytes) noexcept { late_reserve_ = bytes; }
    // The card's free memory now (0 = the device does not report it).
    uint64_t vram_free() const;
    // A request's start (nothing in flight): the card has `need` bytes free beyond the low-water mark, or the expert cache
    // gives slots until it does (ecache_shrink). Never fails a request: what it could not free it reports on stderr.
    std::string ecache_ensure_free(uint64_t need);
    void set_ctx_elastic(bool on) noexcept { ctx_elastic_ = on; }
    uint32_t ctx_limit() const noexcept { return ctx_limit_; }
    // Lane 0 live, no step in flight: its buffers hold at least `need` tokens (up to the limit) on return.
    std::string ctx_reserve(uint32_t need);
private:
    uint64_t mtp_lane_bytes_ = 0;            // an extra lane's head state (0 without the head)
    uint32_t lane_lctx_ = 0, lane_nf_ = 0, lane_nl_ = 0, lane_cc_ = 0;
    uint64_t lane_ple_floats_ = 0;
    bool     want_verify_ = false;
    std::string lane_alloc(uint32_t lane);      // the lane's KV / indexer / DeltaNet / PLE / snapshot buffers (parked slot)
    std::string mtp_lane_alloc(uint32_t lane);  // its head state (the live members when the lane is live)
    std::string ecache_shrink(uint32_t d);      // d slots a layer back to the device (no step in flight)
    void        ecache_alias_test();            // the VRAM page-alias self-test over this stage's cache buffers
    std::string vck_alloc(bool ple);            // the spec-verify checkpoint slabs (ple: this stage owns the PLE block)

    // P4 B17 rows: a lane's state by index (the live members for the live lane, else its parked LaneState) -- no swap.
    struct LaneRef {
        KvCache*       kv = nullptr;
        DeltaNetState* dn = nullptr;
        sycl::half*    idx_kcache = nullptr;
        float*         blk_keys = nullptr;
        std::vector<uint32_t>* blk_done = nullptr;
        float*         ple_conv = nullptr;
        PleHistory*    ple_hist = nullptr;
        uint32_t       max_ctx = 0;
        bool           vision = false;   // mrope / vision spans staged
        int32_t        mrope_delta = 0;  // 2026-10-23: a lane with images ropes its decode rows at (pos + delta)
        uint32_t       mrope_n = 0;      //   (positions below mrope_n are the prompt's: a rows step never holds one)
    };
    LaneRef lane_ref(uint32_t lane) noexcept;
    void run_block_rows(uint32_t L, uint32_t G, const LaneRef* lr, const uint32_t* pos, const int32_t* ids);
    sycl::half* rows_logits_ = nullptr;   // [kMaxRows, vocab] (tail stage, lanes > 1)
};

}  // namespace ie
