// Host-only structural operations for FleetPrefixCache. Every child is owned
// by its parent's map; the back pointer is non-owning and stable until erase.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace ie::fleet_trie {
template<class Node>
void prune_from(Node* n, const std::vector<int32_t>& ids, const Node* protect) noexcept {
    while (n && n->parent && n != protect && !n->is_endpoint && n->children.empty()) {
        auto* parent = n->parent;
        if (!n->depth || n->depth > ids.size()) break;
        auto child = parent->children.find(ids[n->depth-1]);
        if (child == parent->children.end() || child->second.get() != n) break;
        parent->children.erase(child);  // leaf only; never recursively destroys a token chain
        n = parent;
    }
}

template<class Node>
Node* walk_or_create(Node* root, const std::vector<int32_t>& ids) {
    Node* n = root;
    try {
        for (auto key : ids) {
            auto it = n->children.lower_bound(key);
            if (it == n->children.end() || it->first != key) {
                auto child = std::make_unique<Node>();
                child->depth = n->depth + 1;
                child->parent = n;
                it = n->children.emplace_hint(it, key, std::move(child));
            }
            n = it->second.get();
        }
    } catch (...) {
        // No null placeholder, and no allocations while rolling back a partial walk.
        prune_from(n, ids, static_cast<const Node*>(nullptr));
        throw;
    }
    return n;
}

template<class Node>
void clear(std::unique_ptr<Node>& root) noexcept {
    auto* n = root.get();
    while (n) {
        if (!n->children.empty()) { n = n->children.begin()->second.get(); continue; }
        auto* parent = n->parent;
        if (!parent) { root.reset(); return; }
        // We always descended the first edge; after deleting its children this
        // leaf is still the first edge. No worklist allocation in a destructor.
        parent->children.erase(parent->children.begin());
        n = parent;
    }
}
} // namespace ie::fleet_trie
