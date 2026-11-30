// src/core/fleet_prefix_cache.cpp — Qwen3-Next-80B fleet prefix cache.
//
// Trie/LRU mirror src/core/prefix_cache.cpp (per-arch copy is the repo norm);
// the per-device payload + per-card allocation are the only real differences.

#include "ie/fleet_prefix_cache.hpp"
#include "ie/fleet_cache_budget.hpp"
#include "ie/fleet_cache_trie.hpp"
#include "ie/q27_cold_rules.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

#include "ie/allocator.hpp"        // DeviceFleet / DeviceAllocator
#include "ie/qwen3next.hpp"        // Qwen3NextModel (accessors)
#include "ie/qwen35moe_split.hpp"  // Qwen35MoeSplitModel (same per-card surface)
#include "ie/gptoss_tp.hpp"        // GptOssTpModel (KV-only; DeltaNet-free)
#include "ie/qwen3moe_split.hpp"   // Qwen3MoeSplitModel (Coder/Tongyi layer-split; KV-only)
#include "ie/qwen3moe_tp.hpp"      // Qwen3MoeTpModel (Coder/Tongyi tensor-parallel; KV-only)
#include "ie/qwen35_split.hpp"     // Qwen35SplitModel (27B DeltaNet+dense layer-split; KV+DN)
#include "ie/dense_tp.hpp"         // DenseModelTP (the dense fleet class, one card or tensor-parallel; KV-only) -- 2026-10-28 P1

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ie {

namespace {
// P4 B29: a snapshot's device bytes, as KvCache::init / DeltaNetState::init allocate them (fp16 K + V, the int8 shadow + its
// scales when on; the recurrent fp32 state + the fp16 conv state)
uint64_t fpc_kv_bytes(const KvCacheConfig& c) {
    const uint64_t rows = uint64_t(c.n_layers_full) * c.n_kv_heads * c.max_ctx;
    return 2 * rows * c.head_dim * sizeof(sycl::half) + (c.use_int8 ? 2 * (rows * c.head_dim + rows * sizeof(sycl::half)) : 0);
}
uint64_t fpc_dn_bytes(const DeltaNetState& d) {
    return uint64_t(d.config().n_layers_linear) * (d.state_elems_per_layer() * sizeof(float) + d.conv_elems_per_layer() * sizeof(sycl::half));
}
// A short-lived queue per shard/batch has no unrelated submissions. Never
// install a handler on the model queue or ask it to deliver its pending errors.
// The serial lane turn excludes concurrent access to the selected lane/victim.
template<class Work>
bool cold_batch(DeviceAllocator& a, Work work) {
    auto& model = a.queue();
    model.wait(); // producer/destination ready before the independent queue runs
    auto failed = std::make_shared<std::atomic<bool>>(false);
    bool ok;
    {
        sycl::queue q(model.get_context(), model.get_device(),
                      [failed](const sycl::exception_list& es) noexcept { if (es.size()) failed->store(true); },
                      sycl::property_list{sycl::property::queue::in_order{}});
        // Both work callbacks are blocking: cold_copy waits every chunk, and
        // DeltaNetState::reset waits after both memsets. Retain that proof if
        // the redundant final queue fence itself encounters a backend error.
        bool operations_complete=false;
        ok = q27cold::finish_batch([&] { work(q); operations_complete=true; }, [&] { q.wait(); }, [&]() noexcept {
            if (operations_complete) return;
            // A synchronous error from the completion fence is NOT evidence of
            // quiescence. Retry a queue-wide fence without delivering async errors.
            try { q.wait(); } catch (...) {
                // No safe unwinding: an unconfirmed DMA may own a victim or live
                // lane pointer. Loss of both completion fences is not a normal
                // async-copy error. Fail-stop without creating a core dump.
                std::fputs("[fleet-cache] cold queue cannot confirm DMA completion; stopping\n",stderr);
                std::_Exit(EXIT_FAILURE);
            }
        }, [&] { q.throw_asynchronous(); return !failed->load(); });
    }
    return ok && !failed->load(); // includes delivery at queue destruction
}
void cold_copy(sycl::queue& q, void* dst, const void* src, uint64_t len) {
    auto* d=static_cast<uint8_t*>(dst); auto* s=static_cast<const uint8_t*>(src);
    while (len) {
        const size_t n=std::min(len,q27cold::chunk_bytes);
        q.memcpy(d,s,n).wait(); // no shared allocator stage, at most one pageable chunk in flight
        d+=n; s+=n; len-=n;
    }
}
}  // namespace

// The slot holds no trie/model/queue pointers. Only two full TP shards are
// supported. Same format as HostSlotStash, but from a depth-sized victim: K,
// V, fp32 recurrence, fp16 convolution. One pageable mapping includes the key.
struct FleetPrefixCache::ColdSlot {
    struct Shape {
        std::array<uint32_t,9> dims{};
        uint64_t kv{}, state{}, conv{};
        bool operator==(const Shape&) const = default;
    } cards[2];
    uint8_t* data = nullptr;
    size_t bytes = 0;
    uint32_t depth = 0;
    bool shared = false, anchor = false;
    uint64_t spills = 0, hits = 0, skips = 0;
    ~ColdSlot() { drop(); }
    void drop() noexcept { if (data) munmap(data,bytes); data = nullptr; bytes = depth = 0; }
    bool matches(const std::vector<int32_t>& ids) const {
        return q27cold::prefix(data,depth,ids);
    }
    void report(bool on, const char* why, uint32_t n) const {
        if (on) std::fprintf(stderr,"[fleet-cache-trace] decision=cold_%s depth=%u mapped_bytes=%zu spills=%" PRIu64
                    " restores=%" PRIu64 " refusals=%" PRIu64 "\n",why,n,bytes,spills,hits,skips);
    }
    static bool shape(Shape& s, KvCache& kv, DeltaNetState& dn, uint32_t n) {
        const auto& k = kv.config(); const auto& d = dn.config();
        if (!n || !kv.k_ptr() || !kv.v_ptr() || !dn.state_ptr() || !dn.conv_state_ptr() ||
            k.use_int8 || k.max_ctx < n || d.conv_kernel < 2) return false;
        s.dims = {k.n_layers_full,k.n_kv_heads,k.head_dim,d.n_layers_linear,d.n_v_heads,d.v_head_dim,
                  d.k_head_dim,d.conv_channels,d.conv_kernel};
        using q27cold::product;
        s.kv = product({k.n_layers_full,k.n_kv_heads,n,k.head_dim,sizeof(sycl::half)});
        s.state = product({d.n_layers_linear,d.n_v_heads,d.v_head_dim,d.k_head_dim,sizeof(float)});
        s.conv = product({d.n_layers_linear,d.conv_channels,d.conv_kernel-1,sizeof(sycl::half)});
        return s.kv && s.state && s.conv;
    }
    using Clock = std::chrono::steady_clock;
    bool trace = false;
    void copied(const char* op, const Shape* s, Clock::time_point start) const {
        if (!trace) return;
        uint64_t payload=0;
        for (int i=0;i<2;++i) payload+=2*s[i].kv+s[i].state+s[i].conv;
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        std::fprintf(stderr,"[fleet-cache-trace] decision=cold_copy op=%s bytes=%" PRIu64 " wall_us=%lld\n",
                     op,payload,static_cast<long long>(us));
    }
    const char* spill(DeviceFleet& fleet, const Node& ep) {
        if (ep.kv.size()!=2 || ep.dn.size()!=2 || ep.depth!=ep.path.size() || ep.depth>UINT32_MAX) return "shape";
        Shape next[2];
        const uint32_t n = uint32_t(ep.depth);
        uint64_t need = uint64_t(n)*sizeof(int32_t);
        for (int i=0;i<2;++i) {
            if (!fleet.dev(i).ready() || !ep.kv[i] || !ep.dn[i] || ep.kv[i]->config().max_ctx!=n || !shape(next[i],*ep.kv[i],*ep.dn[i],n)) return "shape";
            for (uint32_t l=0;l<next[i].dims[0];++l) if (ep.kv[i]->length(l)!=n) return "shape";
            need += 2*next[i].kv + next[i].state + next[i].conv; // each component <= cap
        }
        const long page = sysconf(_SC_PAGESIZE);
        if (page<=0 || page>65536 || need>q27cold::cap) return "size";
        const uint64_t rounded = ((need+page-1)/page)*page;
        // Include a full extra page for the fixed slot object and allocator metadata.
        static_assert(sizeof(ColdSlot)<4096);
        const uint64_t charge = rounded + std::max<long>(page,4096) + 2*DeviceAllocator::kStageBytes; // retain original 128 MiB transfer headroom
        if (charge>q27cold::cap) return "size";
        drop(); // never hold two blobs; probe after returning the old pages
        if (const char* why=q27cold::admission(charge)) return why;
        void* mem=mmap(nullptr,rounded,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (mem==MAP_FAILED) return "alloc";
        data=static_cast<uint8_t*>(mem); bytes=rounded;
        auto* p=data;
        std::memcpy(p,ep.path.data(),size_t(n)*sizeof(int32_t)); p+=size_t(n)*sizeof(int32_t);
        const auto start=trace ? Clock::now() : Clock::time_point{};
        for (int i=0;i<2;++i) {
            auto& a=fleet.dev(i); auto& s=next[i];
            if (!cold_batch(a,[&](sycl::queue& q) {
                auto copy=[&](const void* src,uint64_t len) { cold_copy(q,p,src,len); p+=len; };
                copy(ep.kv[i]->k_ptr(),s.kv); copy(ep.kv[i]->v_ptr(),s.kv);
                copy(ep.dn[i]->state_ptr(),s.state); copy(ep.dn[i]->conv_state_ptr(),s.conv);
            })) { drop(); return "spill_failed"; }
            cards[i]=s;
        }
        copied("spill",next,start);
        depth=n; shared=ep.shared; anchor=ep.anchor; ++spills; return nullptr;
    }
    bool restore(Qwen35SplitModel& m) const {
        if (m.n_devices()!=2 || !depth) return false;
        for (int i=0;i<2;++i) {
            Shape s;
            if (!m.fleet()->dev(i).ready() || !m.dev_has_kv(i) || !m.dev_has_dn(i) || !shape(s,m.kv_cache(i),m.dn_state(i),depth) || s!=cards[i]) return false;
        }
        const uint8_t* p=data+size_t(depth)*sizeof(int32_t);
        const auto start=trace ? Clock::now() : Clock::time_point{};
        for (int i=0;i<2;++i) {
            auto& a=m.fleet()->dev(i); auto& k=m.kv_cache(i); auto& d=m.dn_state(i);
            const auto& cfg=k.config();
            const uint64_t rows=uint64_t(cfg.n_layers_full)*cfg.n_kv_heads;
            if (!cold_batch(a,[&](sycl::queue& q) {
                auto copy=[&](void* dst,uint64_t len) { cold_copy(q,dst,p,len); p+=len; };
                q27cold::unpack_planes(k.k_ptr(),k.v_ptr(),rows,cfg.max_ctx,cfg.head_dim,depth,copy);
                copy(d.state_ptr(),cards[i].state); copy(d.conv_state_ptr(),cards[i].conv);
            })) return false;
        }
        copied("restore",cards,start);
        for (int i=0;i<2;++i) for (uint32_t l=0;l<cards[i].dims[0];++l) m.kv_cache(i).set_length(l,depth);
        return true;
    }
};
FleetPrefixCache::FleetPrefixCache() = default;
FleetPrefixCache::~FleetPrefixCache() { clear(); }
void FleetPrefixCache::enable_q27_cold() {
    if (n_dev_==2 && !cold_) cold_.reset(new (std::nothrow) ColdSlot);
    if (cold_) cold_->trace=trace_;
}
bool FleetPrefixCache::restore_cold_if_deeper(Qwen35SplitModel& m,const std::vector<int32_t>& ids,uint32_t hot,uint32_t& depth) {
    if (!cold_ || m.fleet()!=fleet_ || m.n_devices()!=2 || !q27cold::prefer(cold_->depth,hot,ids.size()) || !cold_->matches(ids)) return false;
    depth=0;
    try { if (cold_->restore(m)) depth=cold_->depth; } catch (...) {}
    if (depth) { ++cold_->hits; cold_->report(trace_,"restore",depth); }
    else {
        ++cold_->skips; cold_->report(trace_,"restore_failed",cold_->depth); cold_->drop();
        // Both shards may be dirty. Reset recurrence + conv on fresh, checked
        // queues, then clear lengths. If either reset fails, abort this request
        // (the serial lane worker marks it lost); never prefill a partial reset.
        const bool clean=q27cold::reset_both([&](uint32_t i) {
            if (!m.fleet()->dev(i).ready() || !m.dev_has_kv(i) || !m.dev_has_dn(i) || !m.kv_cache(i).ready() ||
                !m.dn_state(i).ready() || !m.dn_state(i).conv_state_ptr()) return false;
            const bool ok=cold_batch(m.fleet()->dev(i),[&](sycl::queue& q) { m.dn_state(i).reset(q); });
            m.kv_cache(i).reset();
            return ok;
        });
        if (!clean) {
            cold_->report(trace_,"reset_failed",0);
            throw std::runtime_error("cold prefix lane reset failed");
        }
        cold_->report(trace_,"reset_ok",0);
    }
    return true;
}

template <class Model>
std::string FleetPrefixCache::init(Model& m,
                                   const FleetPrefixCacheConfig& pcfg) {
    clear(); // old snapshots still belong to the old allocators
    fleet_ = m.fleet();
    n_dev_ = m.n_devices();
    pcfg_  = pcfg;
    const char* trace_env = std::getenv("IE_FLEET_CACHE_TRACE");
    trace_ = trace_env && std::strcmp(trace_env, "1") == 0;
    if (!fleet_ || n_dev_ == 0) return "FleetPrefixCache::init: model not loaded";
    root_  = std::make_unique<Node>();
    return {};
}

FleetPrefixCache::Node* FleetPrefixCache::walk_or_create(
        const std::vector<int32_t>& tokens) {
    return fleet_trie::walk_or_create(root_.get(), tokens);
}

FleetPrefixCache::LookupResult FleetPrefixCache::find_longest_match(
        const std::vector<int32_t>& tokens) {
    LookupResult result;
    Node* cur = root_.get();
    Node* best_endpoint = nullptr;
    if (!cur) return result;

    for (size_t i = 0; i < tokens.size(); ++i) {
        auto it = cur->children.find(tokens[i]);
        if (it == cur->children.end()) break;
        cur = it->second.get();
        if (cur->is_endpoint && (!cold_ || i+1<tokens.size())) best_endpoint = cur;
        if (cur->is_endpoint && cur->anchor) cur->last_access_us = ++tick_;   // (P4 B36: the anchors along the prompt stay fresh)
    }

    if (best_endpoint) {
        ++tick_;
        best_endpoint->last_access_us = tick_;
        result.match_len = uint32_t(best_endpoint->depth);
        result.kv = &best_endpoint->kv;
        result.dn = &best_endpoint->dn;
    }
    if (trace_) trace(best_endpoint ? "lookup_hit" : "lookup_miss", tokens.size(), result.match_len);
    return result;
}

uint32_t FleetPrefixCache::peek_longest_match(const std::vector<int32_t>& tokens) const {
    const Node* cur = root_.get();
    uint32_t best = 0;
    for (size_t i = 0; cur && i < tokens.size(); ++i) {
        auto it = cur->children.find(tokens[i]);
        if (it == cur->children.end()) break;
        cur = it->second.get();
        if (cur->is_endpoint && (!cold_ || i+1<tokens.size())) best = uint32_t(cur->depth);
    }
    if (cold_ && q27cold::prefer(cold_->depth,best,tokens.size()) && cold_->matches(tokens)) best=cold_->depth;
    return best;
}

FleetPrefixCache::Node* FleetPrefixCache::lru_endpoint(const Node* exclude) const {
    Node* lru = nullptr;
    uint64_t lru_t = UINT64_MAX;
    for (Node* ep : endpoints_) {
        if (ep == exclude) continue;
        if (ep->last_access_us < lru_t) {
            lru_t = ep->last_access_us;
            lru = ep;
        }
    }
    return lru;
}

// 2026-10-22: a request lane that fills, or the MTP rounds that start, take their VRAM back from the cache (the 27B at
// --parallel N: the lanes allocate on their first request, so the cache sized itself on the cards with the lanes idle)
uint64_t FleetPrefixCache::held_bytes(uint32_t dev) const {
    uint64_t used = 0;
    for (const Node* ep : endpoints_) {
        if (dev < ep->kv.size() && ep->kv[dev]) used += fpc_kv_bytes(ep->kv[dev]->config());
        if (dev < ep->dn.size() && ep->dn[dev]) used += fpc_dn_bytes(*ep->dn[dev]);
    }
    return used;
}

// Only static decision names and numeric metadata -- never ids, paths, or error messages.
void FleetPrefixCache::trace(const char* decision, uint64_t depth, uint64_t match, uint64_t victim,
                            const std::vector<uint64_t>* need) const {
    for (uint32_t dev = 0; dev < n_dev_; ++dev)
        std::fprintf(stderr, "[fleet-cache-trace] decision=%s depth=%" PRIu64 " matched_depth=%" PRIu64
                     " victim_depth=%" PRIu64 " card=%u held_bytes=%" PRIu64 " budget_bytes=%" PRIu64
                     " need_bytes=%" PRIu64 " entries=%zu max_entries=%u\n",
                     decision, depth, match, victim, dev, held_bytes(dev), pcfg_.max_dev_bytes,
                     need ? (*need)[dev] : uint64_t(0), endpoints_.size(), pcfg_.max_entries);
}

uint64_t FleetPrefixCache::held_bytes_max() const {
    uint64_t mx = 0;
    for (uint32_t dev = 0; dev < n_dev_; ++dev) mx = std::max(mx, held_bytes(dev));
    return mx;
}

void FleetPrefixCache::fit_budget(uint64_t free_min, uint64_t headroom) {
    if (!pcfg_.byte_limit()) return;  // no byte cap to shrink in count-only mode
    const uint64_t fits = held_bytes_max() + (free_min > headroom ? free_min - headroom : 0);
    if (trace_) std::fprintf(stderr, "[fleet-cache-trace] decision=fit_budget previous_budget_bytes=%" PRIu64
                             " free_min_bytes=%" PRIu64 " reserve_bytes=%" PRIu64 "\n",
                             pcfg_.max_dev_bytes, free_min, headroom);
    shrink_budget(pcfg_.max_dev_bytes > fits ? pcfg_.max_dev_bytes - fits : 0);
}

void FleetPrefixCache::shrink_budget(uint64_t bytes) {
    const auto limit = fleet_shrunk_limit(pcfg_.byte_limit(), bytes);
    if (!limit) return;
    pcfg_.set_byte_limit(*limit);
    if (trace_) trace("budget_refit", 0);
    auto over = [&] {
        for (uint32_t dev = 0; dev < n_dev_; ++dev)
            if (held_bytes(dev) > pcfg_.max_dev_bytes) return true;
        return false;
    };
    while (over()) {
        Node* victim = lru_endpoint(nullptr);
        if (!victim) break;
        evict_endpoint(victim, "evict_budget_shrink");
    }
}

void FleetPrefixCache::evict_endpoint(Node* n, const char* reason, uint64_t depth, const std::vector<uint64_t>* need) {
    if (!n || !n->is_endpoint) return;
    if (trace_) trace(reason, depth, 0, n->depth, need);
    n->kv.clear();
    n->dn.clear();
    n->is_endpoint = false;
    auto it = std::find(endpoints_.begin(), endpoints_.end(), n);
    if (it != endpoints_.end()) endpoints_.erase(it);
    std::vector<int32_t> path;
    path.swap(n->path);
    prune(n, path);   // (may free n)
}

void FleetPrefixCache::prune(Node* leaf, const std::vector<int32_t>& tokens) noexcept {
    fleet_trie::prune_from(leaf, tokens, protect_);
}

template <class Model>
std::string FleetPrefixCache::insert(Model& m,
                                     const std::vector<int32_t>& tokens, bool shared, bool anchor) {
    if (!fleet_ || !root_) return "FleetPrefixCache::insert: not initialized";
    if (tokens.empty()) return "FleetPrefixCache::insert: empty token list";
    if (tokens.size() > pcfg_.max_prefix_len) {
        if (trace_) trace("skip_depth_limit", tokens.size());
        return "FleetPrefixCache::insert: tokens.size() exceeds max_prefix_len";
    }

    if (cold_ && cold_->depth==tokens.size() && cold_->matches(tokens)) {
        cold_->shared |= shared; cold_->anchor |= anchor;
        cold_->report(trace_,"refresh",cold_->depth);
        return {};
    }
    // A lazy-lane refit can exhaust the measured budget. Zero here must not
    // silently turn the opt-in tier back into a count-only VRAM cache.
    if (cold_ && !pcfg_.max_dev_bytes) return "skipped: no device snapshot budget";
    Node* node = walk_or_create(tokens);
    struct PruneOnFail {   // P4 B15: a failed snapshot leaves no node behind
        FleetPrefixCache* c; Node* leaf; const std::vector<int32_t>& t; bool armed = true;
        ~PruneOnFail() { if (armed) c->prune(leaf, t); }
    } prune_on_fail{this, node, tokens};
    if (node->is_endpoint) {
        prune_on_fail.armed = false;
        // Idempotent: refresh access timestamp, don't re-snapshot.
        ++tick_;
        node->last_access_us = tick_;
        if (trace_) trace("refresh", tokens.size(), node->depth);
        node->shared = node->shared || shared;
        node->anchor = node->anchor || anchor;   // (P4 B36)
        return {};
    }

    const auto budget = pcfg_.byte_limit();
    if (budget && !*budget) return "skipped: no device snapshot budget";
    const uint32_t N = uint32_t(tokens.size());

    // P4 B29 Fix A: the non-shared endpoints strictly above this one on its path are this conversation's earlier turns, which
    // this snapshot supersedes: drop them first (so the budget / count eviction below does not take another conversation's live
    // entry in their place). Collected first: an eviction prunes the trie, but never `node` (protect_) nor its ancestors (each
    // still leads to `node`). P4 B36: an anchor is superseded only by a later anchor (the conversation's new last query).
    if (pcfg_.supersede && !shared) {
        if (cold_ && !cold_->shared && (anchor || !cold_->anchor) && cold_->depth<N && cold_->matches(tokens)) {
            cold_->report(trace_,"superseded",cold_->depth);
            cold_->drop();
        }
        std::vector<Node*> up;
        Node* cur = root_.get();
        for (size_t i = 0; cur && i + 1 < tokens.size(); ++i) {
            auto it = cur->children.find(tokens[i]);
            if (it == cur->children.end()) break;
            cur = it->second.get();
            if (cur->is_endpoint && !cur->shared && (anchor || !cur->anchor)) up.push_back(cur);
        }
        protect_ = node;
        for (Node* n : up) evict_endpoint(n, "evict_superseded", N);
        protect_ = nullptr;
    }

    // P4 B29: with a per-card budget, make room FIRST (LRU), so the snapshot is never allocated beside a full budget; a
    // snapshot that alone exceeds the budget is skipped without evicting anything.
    if (budget) {
        std::vector<uint64_t> need(n_dev_, 0);
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            if (m.dev_has_kv(dev)) { KvCacheConfig kc = m.kv_cache(dev).config(); kc.max_ctx = N; need[dev] += fpc_kv_bytes(kc); }
            if (m.dev_has_dn(dev)) need[dev] += fpc_dn_bytes(m.dn_state(dev));
        }
        if (trace_) trace("admit_check", N, 0, 0, &need);
        for (uint32_t dev = 0; dev < n_dev_; ++dev) {
            if (fleet_card_fit(0, need[dev], budget) == FleetCardFit::Oversize) {
                if (trace_) trace("skip_oversize", N, 0, 0, &need);
                return "skipped: the snapshot needs " + std::to_string(need[dev] >> 20) + " MiB on card " + std::to_string(dev) +
                       ", over the cache's " + std::to_string(pcfg_.max_dev_bytes >> 20) + " MiB budget";
            }
        }
        auto over = [&] {
            for (uint32_t dev = 0; dev < n_dev_; ++dev) {
                if (fleet_card_fit(held_bytes(dev), need[dev], budget) == FleetCardFit::Evict) return true;
            }
            return false;
        };
        protect_ = node;
        while (over()) {
            Node* victim = lru_endpoint(node);
            if (!victim) break;
            if (cold_) {
                const char* why = nullptr;
                try { why=cold_->spill(*fleet_,*victim); } catch (...) { cold_->drop(); why="spill_failed"; }
                if (why) ++cold_->skips;
                cold_->report(trace_,why ? why : "spill",uint32_t(victim->depth));
            }
            evict_endpoint(victim, "evict_insert_bytes", N, &need);
        }
        protect_ = nullptr;
    }

    // Build the per-card snapshot vectors into LOCALS first; only commit to the
    // node on full success so a mid-loop alloc failure (OOM) frees cleanly and
    // leaves the cache unchanged ("skip insert, don't crash" — there is no free-
    // VRAM query, so a null device alloc surfacing as an init error is the guard).
    KvVec kv_snap(n_dev_);
    DnVec dn_snap(n_dev_);
    for (uint32_t dev = 0; dev < n_dev_; ++dev) {
        DeviceAllocator& a = fleet_->dev(dev);
        sycl::queue&     q = a.queue();
        if (m.dev_has_kv(dev)) {
            KvCacheConfig kc = m.kv_cache(dev).config();
            kc.max_ctx = N;                 // snapshot only needs depth N
            auto snap = std::make_unique<KvCache>();
            if (auto e = snap->init(a, kc); !e.empty())
                return "kv snap dev " + std::to_string(dev) + " init: " + e;
            if (auto e = snap->copy_prefix_from(q, m.kv_cache(dev), N); !e.empty())
                return "kv snap dev " + std::to_string(dev) + " copy: " + e;
            kv_snap[dev] = std::move(snap);
        }
        if (m.dev_has_dn(dev)) {
            auto snap = std::make_unique<DeltaNetState>();
            if (auto e = snap->init(a, m.dn_state(dev).config()); !e.empty())
                return "dn snap dev " + std::to_string(dev) + " init: " + e;
            if (auto e = snap->copy_from(q, m.dn_state(dev)); !e.empty())
                return "dn snap dev " + std::to_string(dev) + " copy: " + e;
            dn_snap[dev] = std::move(snap);
        }
    }

    // Snapshot fully built — now make room and commit.
    protect_ = node;   // an evicted endpoint deeper along node's path must not prune node itself
    while (endpoints_.size() >= pcfg_.max_entries) {
        Node* victim = lru_endpoint(node);
        if (!victim) break;
        evict_endpoint(victim, "evict_entry_limit", N);
    }
    protect_ = nullptr;

    // Complete throwing host work before publishing the endpoint; an allocation
    // failure cannot leave it outside the LRU list or without its eviction key.
    auto path = tokens;
    endpoints_.push_back(node);
    node->kv = std::move(kv_snap);
    node->dn = std::move(dn_snap);
    node->is_endpoint = true;
    node->shared = shared;
    node->anchor = anchor;
    node->path = std::move(path);
    prune_on_fail.armed = false;
    ++tick_;
    node->last_access_us = tick_;
    if (trace_) trace("insert", N);
    return {};
}

uint64_t FleetPrefixCache::total_bytes() const noexcept {
    uint64_t total = 0;
    for (const Node* ep : endpoints_) {
        for (const auto& kv : ep->kv)
            if (kv) total += kv->bytes_per_layer() * kv->config().n_layers_full * 2;  // K+V
        for (const auto& dn : ep->dn)
            if (dn) {
                total += dn->state_elems_per_layer() * dn->config().n_layers_linear * sizeof(float);
                total += dn->conv_elems_per_layer()  * dn->config().n_layers_linear * sizeof(sycl::half);
            }
    }
    return total;
}

void FleetPrefixCache::clear() noexcept {
    cold_.reset();
    endpoints_.clear();
    protect_ = nullptr;
    fleet_trie::clear(root_);
    tick_ = 0;
    fleet_ = nullptr;
    n_dev_ = 0;
}

// Explicit instantiations — the two multi-GPU hybrid models that own per-card
// std::vector<KvCache> + std::vector<DeltaNetState> and expose the accessor set.
template std::string FleetPrefixCache::init<Qwen3NextModel>(
    Qwen3NextModel&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<Qwen3NextModel>(
    Qwen3NextModel&, const std::vector<int32_t>&, bool, bool);
template std::string FleetPrefixCache::init<Qwen35MoeSplitModel>(
    Qwen35MoeSplitModel&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<Qwen35MoeSplitModel>(
    Qwen35MoeSplitModel&, const std::vector<int32_t>&, bool, bool);
// P4 B39: one lane of the crown split by index (the request lanes' snapshots beside a running card pipe)
template std::string FleetPrefixCache::insert<Q35mLaneView>(
    Q35mLaneView&, const std::vector<int32_t>&, bool, bool);
template std::string FleetPrefixCache::init<GptOssTpModel>(
    GptOssTpModel&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<GptOssTpModel>(
    GptOssTpModel&, const std::vector<int32_t>&, bool, bool);
template std::string FleetPrefixCache::init<Qwen3MoeSplitModel>(
    Qwen3MoeSplitModel&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<Qwen3MoeSplitModel>(
    Qwen3MoeSplitModel&, const std::vector<int32_t>&, bool, bool);
template std::string FleetPrefixCache::init<Qwen3MoeTpModel>(
    Qwen3MoeTpModel&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<Qwen3MoeTpModel>(
    Qwen3MoeTpModel&, const std::vector<int32_t>&, bool, bool);
template std::string FleetPrefixCache::init<Qwen35SplitModel>(
    Qwen35SplitModel&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<Qwen35SplitModel>(
    Qwen35SplitModel&, const std::vector<int32_t>&, bool, bool);
// 2026-10-28 (serving campaign P1): the dense fleet class (Nanbeige4.3-33B and every llama / qwen3 dense GGUF on one card
// or tensor-parallel): per-card head-sharded KV, no DeltaNet
template std::string FleetPrefixCache::init<DenseModelTP>(
    DenseModelTP&, const FleetPrefixCacheConfig&);
template std::string FleetPrefixCache::insert<DenseModelTP>(
    DenseModelTP&, const std::vector<int32_t>&, bool, bool);

}  // namespace ie
