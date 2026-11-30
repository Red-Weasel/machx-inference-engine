// Exercise the same tree operations as FleetPrefixCache, without SYCL or model weights.
#include "ie/fleet_cache_trie.hpp"
#include <cstdio>
#include <map>
#include <new>
#include <stdexcept>

namespace ft = ie::fleet_trie;
struct N {
    std::map<int32_t,std::unique_ptr<N>> children;
    N* parent = nullptr;
    size_t depth = 0;
    bool is_endpoint = false;
    static inline int live = 0, until_fail = -1;
    N() {
        if (until_fail == 0) throw std::bad_alloc();
        if (until_fail > 0) --until_fail;
        ++live;
    }
    ~N() { --live; }
};
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
int main() {
    std::vector<int32_t> a(100000, 1), b = a, c = a;
    b[50000] = -2; c[50000] = 3;
    auto root = std::make_unique<N>();
    auto* first = ft::walk_or_create(root.get(), a);
    first->is_endpoint = true;
    const int before = N::live;
    N::until_fail = 17;
    try { ft::walk_or_create(root.get(), c); return 1; } catch (const std::bad_alloc&) {}
    N::until_fail = -1;
    check(N::live == before && ft::walk_or_create(root.get(), a) == first, "partial walk rollback");
    auto* second = ft::walk_or_create(root.get(), b);
    second->is_endpoint = true;
    auto* protected_node = second->parent;
    second->is_endpoint = false;
    ft::prune_from(second, {}, static_cast<const N*>(nullptr)); // malformed eviction key cannot touch siblings
    auto other_key = b; other_key.back() = -3;
    auto* sibling = ft::walk_or_create(root.get(), other_key); sibling->is_endpoint = true;
    ft::prune_from(second, other_key, static_cast<const N*>(nullptr));
    check(second->parent == protected_node && sibling->is_endpoint, "malformed key erased a live branch");
    sibling->is_endpoint = false;
    ft::prune_from(sibling, other_key, static_cast<const N*>(nullptr));
    ft::prune_from(second, b, static_cast<const N*>(protected_node));
    check(protected_node->children.empty() && protected_node->depth == b.size()-1, "insert target lost");
    ft::prune_from(protected_node, b, static_cast<const N*>(nullptr));
    check(N::live == before && first->is_endpoint, "sibling pruned");
    // Clear with multiple deep live branches, including a shared internal endpoint.
    ft::walk_or_create(root.get(), b)->is_endpoint = true;
    ft::walk_or_create(root.get(), c)->is_endpoint = true;
    root->children.begin()->second->is_endpoint = true;
    ft::clear(root); ft::clear(root);
    check(!root && !N::live, "idempotent release left nodes behind");
    std::puts("PASS: 100000-deep branched teardown, partial insert rollback, protected target and sibling");
}
