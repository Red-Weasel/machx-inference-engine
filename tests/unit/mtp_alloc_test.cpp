// Host-only: fail each allocation, then retry with the same destination and owner.
#include "../../src/model/mtp_alloc.hpp"
#include <array>
#include <cstdlib>

int main() {
    using Set = std::array<void*, 4>;
    for (int fail = 0; fail < 4; ++fail) for (bool throws : {false, true}) {
        int storage[5]{}; bool live[4]{};
        std::vector<void*> owned{&storage[4]};  // unrelated, already owned
        Set published{};
        int calls = 0;
        auto attempt = [&](int fail_at) {
            return ie::mtp_alloc_set(published, owned, [&](std::size_t) -> void* {
                int i = calls++;
                if (i == fail_at) { if (throws) throw std::bad_alloc{}; return nullptr; }
                if (i >= 4 || live[i]) std::abort();
                live[i] = true; return &storage[i];
            }, [&](void* p) {
                int i = static_cast<int*>(p) - storage;
                if (i < 0 || i >= 4 || !live[i]) std::abort();
                live[i] = false;
            }, [](Set& set, auto alloc) { for (auto& p : set) p = alloc(1); });
        };
        if (attempt(fail) || calls != fail + 1 || published != Set{} || owned.size() != 1 || owned[0] != &storage[4]) return 1;
        for (bool v : live) if (v) return 2;
        calls = 0;
        if (!attempt(-1) || owned.size() != 5) return 3;
        for (int i = 0; i < 4; ++i) if (!live[i] || published[i] != &storage[i] || owned[i+1] != published[i]) return 4;
    }
}
