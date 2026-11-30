#pragma once

#include <cstddef>
#include <new>
#include <type_traits>
#include <vector>

namespace ie {
// Build an unpublished pointer set. Only this attempt's allocations may be freed.
template<class Set, class Make, class Free, class Fill>
bool mtp_alloc_set(Set& out, std::vector<void*>& owned, Make make, Free release, Fill fill) {
    static_assert(std::is_nothrow_copy_assignable_v<Set>);
    std::vector<void*> pending;
    struct Rollback {
        std::vector<void*>& ptrs;
        Free& release;
        ~Rollback() { for (void* p : ptrs) if (p) release(p); }
    } rollback{pending, release};
    try {
        Set candidate{};
        fill(candidate, [&](std::size_t bytes) -> void* {
            pending.push_back(nullptr); // bookkeeping may throw; reserve the slot before allocating
            pending.back() = make(bytes);
            if (!pending.back()) throw std::bad_alloc{};
            return pending.back();
        });
        owned.insert(owned.end(), pending.begin(), pending.end());
        pending.clear();
        out = candidate;
        return true;
    } catch (const std::bad_alloc&) { return false; }
}
} // namespace ie
