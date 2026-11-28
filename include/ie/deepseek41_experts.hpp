// include/ie/deepseek41_experts.hpp — V4.1 routed experts on V4's residency machinery.
//
// V4's Ds4HostArena (pinned host slots), Ds4ExpertCache (static + streaming VRAM slots, fetch
// from the arena) and the expert-major grouped GEMM path are all keyed by (layer, expert) and a
// slot layout, not by model. After Phase 4's nibble repack a V4.1 expert IS a V4 MXFP4 slot, so
// V4.1 needs only (a) its own slot layout and packer, (b) a loader that fills the arena and the
// static slots from safetensors, and (c) a third tier for the experts that fit neither VRAM nor
// pinned RAM on this box: those are uploaded per call into a transient bank and run in the same
// grouped launch -- a DS4GemmJob takes any bank -- so the cache needs no change.
#pragma once

#include "ie/cpu_moe_mxfp4.hpp"
#include "ie/deepseek4_experts.hpp"
#include "ie/deepseek41.hpp"
#include "ie/expert_stream.hpp"
#include "ie/safetensors.hpp"

#include <cstdio>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <string>
#include <vector>

namespace ie {

// One expert's slot: gate (w1), up (w3), down (w2) as MXFP4 planes in V4's convention --
// nibble plane at off0, E8M0 plane at off1, each 64 B aligned. K/N are contraction/output.
std::string ds41_slot_layout(uint32_t H, uint32_t EF, Ds4SlotLayout& out);
// Tensor parallel (2026-10-20): part `part` of n_parts of every expert -- gate / up rows [ef0, ef0 + EF/n) (their intermediate
// units, N = EF/n) and down's columns over the same units (K = EF/n, a partial sum over them), ef0 = part * EF/n. The
// planes record the checkpoint's shape in src_K / src_N and the slice's origin in k0 / n0; n_parts = 1 is ds41_slot_layout.
// EF's 32-blocks must split evenly (2304 = 72 blocks: 2, 3, 4, 6, 8 parts).
std::string ds41_slot_layout_tp(uint32_t H, uint32_t EF, uint32_t part, uint32_t n_parts, Ds4SlotLayout& out);

// The permute-free on-disk tail (docs/deepseek41/40, C2): the mmap tier's experts written once in
// the engine's slot layout, so a fill is one O_DIRECT pread straight into the staging slot. The
// file is a 4 KiB header, a (layer, expert) -> byte-offset table (n_layers * n_experts u64, 0 =
// absent), then the slots at 4 KiB-aligned offsets. Written by ie-ds41-expert-file; read by the
// tier when IE_DS41_EXPERT_FILE names it (default: none -- the pack path).
constexpr char kDs41ExpertFileMagic[8] = {'I', 'E', 'S', 'L', 'O', 'T', '0', '1'};
struct Ds41ExpertFileHeader {
    char     magic[8];
    uint32_t H = 0, EF = 0, n_layers = 0, n_experts = 0;
    uint64_t slot_bytes = 0;      // == ds41_slot_layout(H, EF).bytes
    uint64_t table_off = 0;       // byte offset of the offset table
    uint64_t n_slots = 0;
    uint32_t cutoff = 0;          // the ranking position from which experts were written (informational)
    uint32_t reserved = 0;
    uint64_t weights_id = 0;      // 2026-10-21: SafetensorsModel::files_id() of the weights the slots were packed from;
                                  // 0 in a file written before (the zero-filled header page): not checked
};
// Read one slot -- or its slice-th of n_slices page-granular slices -- from the file at byte offset
// `off` into `dst` (4 KiB-aligned, e.g. an imported staging slot) with O_DIRECT preads on `dfd`;
// `ns_read`, when given, accumulates the syscall time.
std::string ds41_slot_pread_file(int dfd, uint64_t off, void* dst, uint64_t bytes, uint32_t slice, uint32_t n_slices, uint64_t* ns_read);
// The vectorised nibble-plane permute against its scalar reference on a random plane of `bytes`
// (a multiple of 16): true iff byte-identical. The tier test runs it on the model's plane sizes.
bool ds41_permute_plane_selftest(uint64_t bytes, uint32_t seed);

// Pack one expert (w1, w3, w2 as bound) into `dst`, laid out by ds41_slot_layout: the nibble
// planes are permuted from V4.1's sequential order into the engine's interleaved one (the Phase
// 4 shuffle, on the host), the scale planes copied verbatim. `dst` may be a pinned arena slot
// or a staging buffer. Returns "" or a shape diagnostic.
std::string ds41_slot_pack(const Ds4SlotLayout& lay, const Ds41Tensor& w1, const Ds41Tensor& w3,
                           const Ds41Tensor& w2, void* dst);

// The same pack, byte for byte, with the planes READ from the shard file -- O_DIRECT when the
// shard has that descriptor, buffered pread otherwise -- into `bounce` (page-aligned, at least
// ds41_pack_bounce_bytes(lay)), then the nibble planes permuted from the bounce into `dst` and
// the scales copied. Nothing touches the mapping and nothing READS `dst`: measured
// (docs/deepseek41/23) the mapping's page-fault path is ~2 GB/s here, buffered pread into and
// in-place permute from a pinned slot the same, while this NVMe reads 9-10 GB/s either way
// into ordinary memory. Safe to call from several threads on distinct `dst`/`bounce`.
uint64_t    ds41_pack_bounce_bytes(const Ds4SlotLayout& lay);
// `ns_read` / `ns_permute`, when given, receive this call's time in the read syscalls and in
// the permute+copy (nanoseconds), for the phase accounting.
// `slice` / `n_slices`: read and permute only the slice-th of n_slices equal (16-byte aligned)
// parts of every plane -- the decode shape (Phase 11), where a layer has one or two mmap experts
// and the reader threads would otherwise sit idle while one of them walks 17.9 MiB alone.
std::string ds41_slot_pack_pread(const Ds4SlotLayout& lay, const SafetensorsModel& store,
                                 const Ds41Tensor& w1, const Ds41Tensor& w3, const Ds41Tensor& w2,
                                 void* dst, void* bounce, uint64_t* ns_read = nullptr, uint64_t* ns_permute = nullptr,
                                 uint32_t slice = 0, uint32_t n_slices = 1);

struct Ds41TierStats {
    uint32_t experts_static = 0, experts_pinned = 0, experts_mmap = 0;   // occupied experts by tier, this call
    uint32_t stream_hits = 0;            // of experts_pinned: served from a stream slot with no transfer (the cache's counter)
    uint32_t experts_cpu = 0;            // of experts_pinned: misses computed on the CPU from the arena (Phase 13, T = 1 only)
    uint32_t cpu_runs = 0;               // B66: the distinct experts among them (each read once from the arena)
    uint32_t experts_mmap_file = 0;      // of experts_mmap: filled by one direct pread from the expert file (Phase 15 C2)
    double   ms_cpu = 0;                 // the CPU leg's wall, dispatch to join (overlaps the groups)
    double   ms_cpu_work = 0;            // the worker's own compute time inside that leg
    uint64_t bytes_pinned_to_vram = 0;   // arena -> stream slot (H2D, no repack)
    uint64_t bytes_mmap_to_vram   = 0;   // mmap  -> transient bank (read + repack + H2D)
    double   ms = 0;
    // phase breakdown of `ms` (docs/deepseek41/23, criterion 1): prep = host counting sort +
    // the gather/quant submits; mmap = the whole mmap-tier fill (reads + DMAs), wall; mmap_pack =
    // the host pread + permute batches alone, wall (their DMAs overlap the next batch);
    // groups = the fetch/GEMM group loop + scatter, wall
    double   ms_prep = 0, ms_mmap = 0, ms_mmap_pack = 0, ms_groups = 0;
    // inside mmap_pack, summed over the reader threads then divided by their count (so the two
    // are on the wall-time scale of mmap_pack): the read syscalls, and the permute + scale copy
    double   ms_mmap_read = 0, ms_mmap_permute = 0;
    // the mmap fill runs on a reader thread, overlapped with the static/pinned groups; the mmap
    // experts' own GEMMs run last, after the fill: ms ~= prep + max(mmap, groups) + mmap_group
    double   ms_mmap_group = 0;
    double   ms_tail = 0;                // the scatter and the transient bank's free, after the mmap group (gate 8b finding 1)
    // the main thread's chain is prep -> spawn -> groups -> join -> mmap_group -> tail, and those six
    // sum to `ms` by construction; `mmap` is the reader's leg, overlapped with groups (+ join)
    double   ms_spawn = 0, ms_join = 0;
};

// What the tier needs from a model (docs/mimo26/00_PORT_PLAN.md P2): the dims, the shard store and, per MODEL
// layer, the E-long arrays of (nibble, E8M0) expert planes. V4.1 and MiMo-V2.6 both ship compressed-tensors
// MXFP4 experts as sibling safetensors, so one tier serves both; `from` is the V4.1 adapter.
struct Ds41ExpertLayer { const Ds41Tensor* exp_w1 = nullptr; const Ds41Tensor* exp_w3 = nullptr; const Ds41Tensor* exp_w2 = nullptr; };
struct Ds41ExpertSource {
    const SafetensorsModel* store = nullptr;
    uint32_t H = 0, EF = 0, n_experts = 0, top_k = 0;
    uint32_t n_text_layers = 0;             // what the expert file's header must say (V4.1: n_layers)
    std::vector<Ds41ExpertLayer> layers;    // indexed by model layer; null planes where a layer has no routed experts
    std::string expert_file;                // the permute-free tail file for this tier ("" = the pack path)
    // The expert down rows land fp32 on EVERY route and the scatter reads fp32 (the XMX prefill route always did; the
    // int-dot route writes DS4GemmJob::y32, the CPU leg its fp32 rows). MiMo-V2.6 (docs/mimo26): its SwiGLU has no clamp
    // and an expert the noaux_tc bias selects at a ~1e-5 weight emitted a raw down output of 150,585 -- past fp16's
    // 65504 in the int-dot route's fp16 row store, a NaN step. V4.1: false (fp16 rows for T <= 8, bit for bit).
    bool fp32_out = false;
    // MiMo-V2.6 (docs/mimo26/P7_FIX64_FIX70.md section 6, fix-list #74): the XMX route's SwiGLU products are stored fp16 for
    // the down GEMM, and with no clamp one can pass 65,504 -- expert 70 at layer 47 reached 67,504 at a ~0 routing weight
    // and turned the row NaN. On: a row that overflowed is rescaled by a power of two (ds4_swiglu_f16_rescale_overflow) and
    // its routing weight scaled back before the fp32 scatter; rows that did not overflow are untouched. V4.1: false.
    bool f16_rescale = false;
    // V4.1: the layer kind's counts at `first_layer` (the MTP stages route 128 / 3), IE_DS41_EXPERT_FILE for a text-layer tier.
    static Ds41ExpertSource from(const DeepSeek41Model& m, uint32_t first_layer);
};

// The three tiers for a contiguous range of layers on one device.
class Ds41ExpertTier {
public:
    ~Ds41ExpertTier();
    // `ranking[L]` (model layer index) lists all E experts most-important-first; ranks
    // [0, n_static) become static VRAM slots, [n_static, n_static + n_pinned) pinned host
    // slots, the rest the mmap tier. `stream_slots` evictable VRAM slots per layer serve the
    // pinned tier's misses. `max_tokens` sizes the batch workspace.
    // Expert parallel (docs/deepseek41/38): with `n_parts` > 1 this tier serves only the experts
    // at ranking positions == `part` (mod n_parts) of every layer -- the counts above apply to
    // that subset, in its ranking order -- and the others are tier 3, "not this tier's": never
    // resident, skipped by moe(), their packed rows given weight 0 and zeroed so the scatter
    // adds nothing. The default (one part) is byte-for-byte the whole tier; `part == n_parts`
    // is the empty subset (no expert of any layer: the control arm of docs/38).
    std::string init(sycl::queue& q, const DeepSeek41Model& m, uint32_t first_layer, uint32_t n_layers,
                     const std::vector<std::vector<uint32_t>>& ranking,
                     uint32_t n_static, uint32_t n_pinned, uint32_t stream_slots, uint32_t max_tokens,
                     uint32_t part = 0, uint32_t n_parts = 1,
                     uint32_t n_elastic = 0, uint64_t elastic_block_bytes = 0);
    // The same over any model's expert planes (MiMo-V2.6: docs/mimo26).
    std::string init(sycl::queue& q, const Ds41ExpertSource& s, uint32_t first_layer, uint32_t n_layers,
                     const std::vector<std::vector<uint32_t>>& ranking,
                     uint32_t n_static, uint32_t n_pinned, uint32_t stream_slots, uint32_t max_tokens,
                     uint32_t part = 0, uint32_t n_parts = 1,
                     uint32_t n_elastic = 0, uint64_t elastic_block_bytes = 0);
    void free_storage(sycl::queue& q);

    // Elastic region (docs/deepseek41/105): pass-throughs to the stream cache. The forward lends the block
    // as its prefill-chunk scratch and reclaims it for decode. No-ops when the cache has no elastic slots.
    void*    lend_elastic(sycl::queue& q) { return cache_.lend_elastic(q); }
    void     reclaim_elastic() { cache_.reclaim_elastic(); }
    bool     has_elastic() const { return cache_.elastic_slots() > 0; }
    uint64_t elastic_block_bytes() const { return cache_.elastic_block_bytes(); }

    // y[T, H] = routed MoE for model layer L (must be in this tier's range); y is zeroed here.
    // x is the post-ffn_norm stream [T, H] fp32; ridx/rw are HOST [T*top_k] from the router.
    std::string moe(sycl::queue& q, uint32_t L, const float* x, const int32_t* ridx, const float* rw,
                    uint32_t T, float* y, float swiglu_limit);

    const Ds41TierStats& last() const { return st_; }
    // Expert parallel, bit-exact (docs/deepseek41/38): the tier that serves the OTHER card's share
    // runs moe() with `ep_export` set -- everything as usual, but no scatter: its packed rows
    // (fp16, as its GEMMs wrote them) stay in the batch workspace, `ep_rows()` lists which packed
    // rows are its experts', and `packed_yp()` is the buffer. The owner's tier runs with an
    // `ep_import` hook, called on its queue after its own rows are written and before its
    // scatter: the hook drops the other tier's rows into the same packed positions (the packing
    // is the same counting sort of the same routing on both), the alien weights stay REAL, and
    // the one scatter then accumulates the six products in the same order as the whole tier.
    void set_ep_export(bool on) { ep_export_ = on; }
    // The CPU miss split's cores for THIS tier, set before init (docs/deepseek41/42 step 3: under
    // expert parallel each card's tier gets its own part of the leg's cores); empty = the env / default.
    void set_cpu_cores(std::string cores) { cpu_cores_override_ = std::move(cores); }
    // 2026-10-20: this card's host->card rate (init_resident's probe), set before init. With it the CPU leg's start measures
    // its own rate and scales the shares' defaults to the box (ds41_qstar_factor); 0 (MiMo, the tools) = the defaults as swept.
    void set_link_gbs(double gbs) { link_gbs_ = gbs; }
    // Tensor parallel (2026-10-20), set before init: this tier holds part `part` of n_parts of EVERY expert (ds41_slot_layout_tp)
    // in each of its tiers, so its moe() output is a partial sum the cards add up. 1 part = the whole expert, as before.
    void set_tp(uint32_t part, uint32_t n_parts) { tp_part_ = part; tp_n_ = n_parts ? n_parts : 1u; }
    // 2026-10-20: the CPU leg's activations copied to the host AHEAD of the call -- enqueued on `q` before a host wait the
    // caller makes anyway (the routing readback), so the next moe() on the same x and T finds them there and skips its own
    // copy-and-wait. The bytes are the same; only a GPU round trip per layer goes. Without the caller's wait in between the
    // call would read a copy in flight, so the forward stages right before its readback and nowhere else.
    void stage_x(sycl::queue& q, const float* x, uint32_t T);
    // B66: the leg's team size for the next calls (1..its cores; the team's first n threads, each pinned to its core in the
    // core list's order); only between calls. Bits do not depend on it (rows are independent).
    void set_cpu_threads(int n) { if (!cpu_.cores.empty()) cpu_.nthreads = std::max(1, std::min(n, int(cpu_.cores.size()))); }
    int  cpu_threads() const { return cpu_.nthreads; }
    int  cpu_core_count() const { return int(cpu_.cores.size()); }
    const std::vector<int>& cpu_cores() const { return cpu_.cores; }   // the leg's cores (empty: no leg)
    // The CPU leg's PCIe share of the pinned misses at 2..kMaxRows rows (CpuMiss::qstar_multi; IE_DS41_QSTAR_MULTI at init). A
    // caller whose rows come from SEVERAL sequences (MiMo-V2.6 P4 B3 groups: the rows share almost no experts, so an expert
    // carries ~1 row and the split is closer to the one-row q*) sets its own share before moe() and restores this one after.
    float qstar_multi() const { return cpu_.qstar_multi; }
    void  set_qstar_multi(float v) { cpu_.qstar_multi = std::max(0.f, std::min(1.f, v)); }
    // The one-row share (CpuMiss::qstar; IE_DS41_QSTAR at init). P4 B19: the lane pipe sets IE_DS41_QSTAR_LANES around a one-row
    // step while several lanes are in flight (ds41_step_qstar) and restores this one after.
    float qstar() const { return cpu_.qstar; }
    void  set_qstar(float v) { cpu_.qstar = std::max(0.f, std::min(1.f, v)); }
    void set_ep_import(std::function<std::string(sycl::queue&, sycl::half* yp, uint32_t rows)> fn) { ep_import_ = std::move(fn); }
    // Phase 18 (docs/deepseek41/46 term 1): called once per moe() on the caller's thread right after the
    // first group's fetch is issued -- work enqueued on the queue there runs under that group's DMAs
    void set_pre_groups(std::function<void()> fn) { pre_groups_ = std::move(fn); }
    const std::vector<int32_t>& ep_rows() const { return ep_rows_; }
    sycl::half* packed_yp() const { return static_cast<sycl::half*>(bws_.yp); }
    uint64_t vram_bytes() const { return cache_.device_bytes(); }
    uint64_t pinned_bytes() const { return arena_.total_bytes() + cpu_.x_bytes; }   // (+ the CPU leg's pinned activations, B13)
    // ADAPTIVE RESIDENCY (2026-11-11). The caller inits the tier with n_static = 0 and ALL the card's slots as stream
    // slots (every expert then has a pinned host copy), calls set_adaptive and prewarm: the VRAM set starts as the ranking
    // file's top experts and from there follows the traffic -- a decode step's uploads (the same share of its misses as
    // before) go to the experts used most lately and replace the least recently used ones; a prefill may only replace
    // `prefill_pool` slots a layer (the fixed tier's stream slots), so reading a prompt does not flush the set.
    // Measured first on a trace (scripts/ds41_cache_sim.py): MiMo-V2.6 misses 52 -> 37 % / 43 -> 26 % at the same uploads.
    void set_adaptive(bool on, uint32_t prefill_pool) { adaptive_ = on; adapt_pool_ = std::max(2u, prefill_pool); if (on) { exchange_ = false; heat_growth_ = 1.02f; } }
    // EXCHANGE's default for this tier's model, before init (IE_DS41_EXCHANGE=1 / =0 names it either way). DeepSeek-V4.1: on.
    void set_exchange_default(bool on) { exchange_default_ = on; }
    bool exchange() const { return exchange_; }
    bool adaptive() const { return adaptive_; }
    std::string prewarm(const std::vector<std::vector<uint32_t>>& ranking);
    uint32_t n_static() const { return cache_.static_slots(); }
    uint32_t n_stream() const { return cache_.stream_slots(); }
    uint32_t n_pinned() const { return np_; }
    // 0 static VRAM, 1 pinned host, 2 mmap, 3 not this tier's part -- for model layer L in this
    // tier's range (2 otherwise)
    uint32_t tier_of(uint32_t L, uint32_t e) const {
        return ready_ && L >= L0_ && L < L0_ + nL_ && e < E_ ? tier_[L - L0_][e] : 2u;
    }
    // Router lookahead prefetch (2026-11-28, IE_DS41_PREFETCH): start the uploads of up to `cap` of `ids` (model layer
    // L's experts, most likely first) that live in pinned RAM and are not on the card, into L's stream slots, WITHOUT
    // waiting. moe(L) waits for them before it reads a slot, so a wrong guess costs link time and a stream slot,
    // never a wrong value. One pending prefetch per layer.
    void prefetch(uint32_t L, const int32_t* ids, uint32_t n, uint32_t cap);
    // ... asked for BEFORE moe(): moe issues it right after its own uploads, so the guesses ride the link while this
    // layer's experts compute and never delay a real miss or the next layer's pick readback more than they must.
    void request_prefetch(uint32_t L, const int32_t* ids, uint32_t n, uint32_t cap) {
        pf_req_n_ = std::min<uint32_t>(n, 16); pf_req_L_ = L; pf_req_cap_ = cap; std::copy_n(ids, pf_req_n_, pf_req_ids_);
    }
    uint64_t prefetch_issued() const { return pf_issued_; }
    // is model layer L's expert e in VRAM right now (the fixed set, or a stream slot)? Read-only (the lookahead probe).
    bool on_card(uint32_t L, uint32_t e) const {
        if (!ready_ || L < L0_ || L >= L0_ + nL_ || e >= E_) return false;
        return tier_[L - L0_][e] == 0 || (tier_[L - L0_][e] != 3 && cache_.is_resident(L - L0_, e));
    }

private:
    Ds41ExpertSource src_;
    uint32_t L0_ = 0, nL_ = 0, E_ = 0, TK_ = 0, H_ = 0, EF_ = 0, np_ = 0;
    Ds4SlotLayout   lay_;
    Ds4HostArena    arena_;
    Ds4ExpertCache  cache_;
    DS4ExpertBatchWs bws_{};
    // Phase 18 (docs/deepseek41/46 term 1): the packing's per-call H2D copies staged through pinned host
    // memory, so their enqueue never blocks the host thread behind work already on the in-order queue
    // (from a pageable vector it did, and held the first group's fetch behind the shared expert's kernels)
    int32_t* h_row_tok_ = nullptr; int32_t* h_tk2p_ = nullptr; float* h_w_pk_ = nullptr; float* h_w_pk2_ = nullptr;
    // Pinned staging slots: the mmap tier's per-call path and the static installs at load both
    // pread-pack into them (kReaders at a time) and DMA from them; two batches of readers fit,
    // so batch k's DMAs overlap batch k+1's reads.
    std::vector<uint8_t*> mm_stage_;
    uint32_t mm_stage_slots_ = 16;
    // Phase 15 C2 (docs/deepseek41/40): with IE_DS41_EXPERT_FILE the staging slots are anonymous
    // huge-page memory imported into the driver (O_DIRECT cannot land in host USM: EFAULT), the
    // file's (layer, expert) -> offset table is held here, and an mmap expert the file covers is
    // filled by one direct pread instead of pread + permute. Without the file: byte-for-byte today's.
    bool                  stage_imported_ = false;
    // 2026-10-27 (docs/research/2026-10-27-card0-kernel-queue-wedge-recurrence.md): an imported pointer is a userptr
    // mapping the driver does not pin -- each page the kernel moved forced a rebind on the card's own migrate queue, the
    // queue that hung in three of three unrecoverable card-0 wedges. The slots are MAP_HUGETLB pages when a pool is
    // reserved (vm.nr_hugepages): never swapped, split, collapsed or compacted. mm_stage_bytes_ is what each slot maps
    // (lay_.bytes, or that rounded up to the huge page) and what the import and the munmap cover.
    bool                  stage_hugetlb_ = false;
    size_t                mm_stage_bytes_ = 0;
    void*                 ze_drv_ = nullptr; void* ze_release_ = nullptr;
    int                   mm_file_fd_ = -1;
    std::vector<uint64_t> mm_file_off_;       // [layer of this tier][expert] -> byte offset, 0 = absent; empty = no file
    std::vector<void*> bounce_;                // per reader thread, page-aligned ordinary memory
    // The mmap tier's DMAs go on their own in-order queue (same device and context) so they run
    // beside the compute queue's GEMMs instead of in line with them.
    std::unique_ptr<sycl::queue> dq_;
    // The mmap tier's transient bank, kept across calls and grown when a call needs more: a
    // per-call malloc_device of ~1 GiB cost 3.4 s per pp2048 pass (docs/deepseek41/23, run J).
    uint8_t* mm_dev_ = nullptr; size_t mm_dev_cap_ = 0;
    int32_t* row_shift_ = nullptr;   // Ds41ExpertSource::f16_rescale: per packed row, the power of two its SwiGLU row was stored at
    std::vector<std::vector<uint8_t>> tier_;   // [layer][expert]: 0 static, 1 pinned, 2 mmap, 3 not this part
    std::vector<sycl::event> pf_ev_; std::vector<uint8_t> pf_pending_; uint64_t pf_issued_ = 0;   // the lookahead prefetch, per layer
    uint32_t pf_req_n_ = 0, pf_req_L_ = 0, pf_req_cap_ = 0; int32_t pf_req_ids_[16] = {};
    bool ep_export_ = false;                   // expert parallel: leave the packed rows, skip the scatter
    std::function<std::string(sycl::queue&, sycl::half*, uint32_t)> ep_import_;   // ... or import the other tier's rows before it
    std::function<void()> pre_groups_;                                             // Phase 18: the owner's shared expert, under the first fetch
    std::vector<int32_t> ep_rows_;             // the last call's packed rows that are this tier's experts'
    Ds41TierStats   st_;
    bool ready_ = false;
    bool adaptive_ = false; uint32_t adapt_pool_ = 8;
    // PROMOTION (default ON, IE_DS41_PROMOTE=0 off; 2026-11-11): the RAM tier follows the traffic too. A decode step that reads an expert
    // from the NVMe tier already holds its bytes in a staging slot; when that expert has been used more lately than the
    // coldest RAM expert of the layer (one this step does not use and no VRAM slot holds), the bytes are copied into that
    // expert's RAM home and the two trade tiers. No extra RAM, no extra read. Not under expert / tensor parallel.
    // DeepSeek-V4.1 at docs/MODEL_SETTINGS.md's launch, one conversation (prose / code / prose): 12.4 / 6.9 / 10.6 -> 14.1 / 13.1 / 14.6 tok/s,
    // NVMe uses 7.2 / 5.6 % -> ~1 %; greedy with the CPU leg off: the replies identical with it on and off (3,581 promotions).
    bool promote_ = false; uint64_t promoted_ = 0;
    // EXCHANGE (2026-11-12; DeepSeek-V4.1 default ON, IE_DS41_EXCHANGE=0 off; elsewhere IE_DS41_EXCHANGE=1): the fixed VRAM set follows the traffic. At the end of a decode step the
    // hottest RAM expert the step found in a stream slot trades places with the coldest fixed-set expert the step did not
    // use (Ds4ExpertCache::exchange_static: one read-back into the RAM home, one VRAM copy), and a step's uploads go to the
    // experts used most lately. No extra RAM or VRAM. Not under expert / tensor parallel.
    // An exchange costs ~0.8 ms of the card (measured: 6 a token took back 5 of the 6 ms the better set saved), so they
    // are kept rare: the candidate must carry 4x the heat of the one it replaces, the heat has a long memory (0.3 % a
    // step) and a layer waits 8 steps after one. The replay (the 2026-11-11 trace): 0.8 a token and card instead of 2.9
    // for 1 point less of the experts in VRAM.
    // DeepSeek-V4.1 at docs/MODEL_SETTINGS.md's launch, the 2026-11-11 conversation: 16.4 -> 17.7 tok/s (the CPU leg's experts a
    // token 58 -> 44), three requests at once 13.8 -> 17.2 together; greedy with the CPU leg off: replies identical on / off.
    bool exchange_ = false, exchange_default_ = false; uint64_t exchanged_ = 0; float heat_growth_ = 1.02f;
    // a layer's last exchange: its copies are waited before that layer's next call (only that layer's calls read the RAM home
    // or the two slots; the next call is a token later, so the wait finds them done) and before the storage is freed
    std::vector<sycl::event> xchg_ev_; std::vector<uint8_t> xchg_pending_;
    std::vector<uint32_t> xchg_cool_;   // [layer] decode steps until the layer may exchange again (8 after an exchange)
    void xchg_drain() noexcept { for (size_t i = 0; i < xchg_pending_.size(); ++i) if (xchg_pending_[i]) { try { xchg_ev_[i].wait(); } catch (...) {} xchg_pending_[i] = 0; } }
    struct Promo { uint32_t x = 0, y = 0; void* home = nullptr; bool done = false; };
    std::vector<float> heat_;        // [layer * E]: an expert's decode uses, the older ones decayed (heat_inc_ grows 2 % a step)
    std::vector<float> heat_inc_;    // [layer]
    // IE_DS41_PICK_TRACE=<prefix> (2026-11-11): every expert a decode / verify step (<= 16 rows) uses, appended to
    // <prefix>.L<first layer>.u32 as uint32 = (layer << 16) | (resident now << 14) | (tier << 12) | expert, a step's layer opened by
    // 0xFFFF0000 | rows. What scripts/ds41_cache_sim.py replays through other residency policies. Off: no file, no cost.
    std::FILE* pick_trace_ = nullptr; bool pick_trace_tried_ = false;
    bool empty_ = false;                       // the empty subset (part == n_parts): no storage at all, moe() returns at once
    bool share_ = false;                       // a parity share of every layer (expert parallel): the CPU split's q* default is 0.60 then (docs/52)
    // ---- the decode miss path (docs/deepseek41/34): at T = 1, a share of the pinned MISSES is
    // computed on the CPU from the arena by a persistent worker whose OpenMP team sits on its own
    // cores, concurrently with the GPU groups. Phase 20 (docs/deepseek41/49): each CPU expert's output
    // lands as ITS PACKED fp16 ROW (the routing weight stays real; the one scatter applies it), so an
    // exporting tier's CPU rows travel like its GPU rows and the split works under expert parallel.
    // IE_DS41_CPU_MISS=1 enables; IE_DS41_QSTAR = the PCIe share of the misses (default 0.30 =
    // 1.2 / (1.2 + 2.75) experts per ms, measured); IE_DS41_CPU_CORES (default ds41_cpu_leg_default_cores: 8-19 here, the E-cores).
    struct CpuMiss {
        bool on = false; float qstar = 0.30f; std::vector<int> cores; int nthreads = 0;
        // Phase 59 (docs/deepseek41/98): the leg also serves 2..kMaxRows-row decode steps (a speculative verify); its
        // own PCIe share, because a CPU expert costs per ROW routed to it and a transfer per expert
        static constexpr uint32_t kMaxRows = 8; float qstar_multi = 0.20f;   // swept 0.10-0.65 on 8-row verifies: 0.20 best (docs/98)
        // A prompt chunk of up to `cont_rows` rows (a continuation -- a tool result, a user turn -- or a prefill chunk) takes
        // the leg too: a 26-row continuation moved 1,832 pinned experts (32.6 GB) over PCIe for ~2.5 rows each. It is split
        // by cost -- the experts with the most rows go over PCIe until the transfers' time covers the CPU's remaining rows,
        // at the rate ratio qstar_cont (at one row per expert the split IS q*; swept 0.15-0.40, 0.30 best). Continuation
        // prefill -22..-45 %, a 10k fresh prompt -17 %; 16k-token wikitext PPL +0.00055 +/- 0.00066 nats (t = 0.83).
        // ON by default (owner decision 2026-09-21); IE_DS41_CPU_CONT_ROWS=0 turns it off, IE_DS41_QSTAR_CONT the ratio.
        uint32_t cont_rows = 2048; float qstar_cont = 0.30f; bool f32 = false;   // f32: this request also writes h_rows32
        uint32_t max_rows() const { return std::max(kMaxRows, cont_rows); }
        std::thread th; std::mutex mu; std::condition_variable cv; bool stop = false, pending = false, done = true;
        std::atomic<bool> pending_a{false}, done_a{true};   // B66: pending / done for a short spin before the cv sleep
        const Ds4SlotLayout* lay = nullptr; float limit = 0.f;
        struct Item { const void* slot; uint32_t row, tok; };
        std::vector<Item> work;                               // (arena slot, its packed row, that row's token)
        // pinned host: the activations [max_rows, H]. Pinned, not a std::vector: NEO 26.35 serves a small device-to-host copy
        // into pageable memory by CPU reads through the BAR (~0.35 ms for one 16 KiB row, 30x the pinned copy; P4 B13, 2026-09-27)
        float* x = nullptr;
        const float* x_staged = nullptr; uint32_t x_staged_rows = 0;   // stage_x: x's source and rows, until the next moe()
        uint64_t x_bytes = 0;                                 // its size (pinned_bytes counts it)
        std::optional<sycl::context> x_ctx;                   // its context: the destructor frees it when free_storage never ran
        std::vector<float> scratch, out;                      // host: per row of a run, EF*2 and H
        std::vector<float> fscratch;                          // B66: cpu_experts_mxfp4_fused's (cpu_experts_fused_scratch)
        std::vector<CpuExpertJob> jobs;                       // B66: the work list's runs, one job per expert
        double work_ms = 0;                                   // the last request's compute time
        uint32_t runs = 0;                                    // B66: the last request's distinct experts
        sycl::half* h_rows = nullptr;                         // pinned host: the rows, [max_rows * top_k, H] fp16, in work order
        float* h_rows32 = nullptr;                            // the same rows fp32 for a continuation chunk: the XMX route lands fp32
    };
    CpuMiss cpu_;
    std::string cpu_cores_override_;
    double link_gbs_ = 0;                      // set_link_gbs
    uint32_t tp_part_ = 0, tp_n_ = 1;          // set_tp
    double cpu_probe_gbs();                    // the leg's rate on pinned experts, GB/s of weights; 0 = not measured
    // The mmap fill's reader: a PERSISTENT thread per affinity mode ([0] the calling thread's partition -- decode --, [1]
    // every core -- prefill with the CPU leg on), so its OpenMP team is created once. It used to be a fresh std::thread
    // per moe() call, and libiomp5 never reclaimed the teams those threads opened: a served process reached 94,178
    // threads and grew ~10,000 threads / ~0.5 GB of stacks per 120-token reply (2026-09-16, docs/deepseek41/88).
    struct MmReader {
        std::thread th; std::mutex mu; std::condition_variable cv;
        std::function<void()> job; bool pending = false, done = true, stop = false;
    };
    MmReader mmr_[2];
    void mm_reader_post(int which, std::function<void()> job);   // starts the thread on first use (it inherits the caller's affinity)
    void mm_reader_wait(int which);
    void mm_reader_stop();
    void cpu_start(sycl::queue& q);
    void cpu_stop();
    void cpu_run();
};

}  // namespace ie
