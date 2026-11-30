// A snapshot source/destination can be destroyed by its caller as soon as a
// copy throws. Do not unwind past it while an earlier submission is in flight.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace ie {
template<class Queue>
class SnapshotCopyFence {
    Queue& queue_;
    int exceptions_ = std::uncaught_exceptions();
public:
    explicit SnapshotCopyFence(Queue& q) noexcept : queue_(q) {}
    SnapshotCopyFence(const SnapshotCopyFence&) = delete;
    ~SnapshotCopyFence() noexcept {
        if (std::uncaught_exceptions() <= exceptions_) return; // normal path already waits for events
        try { queue_.wait(); }
        catch (...) {
            std::fputs("[cache] snapshot queue could not confirm copy completion; stopping\n", stderr);
            std::_Exit(EXIT_FAILURE); // freeing either side is unsafe; don't invoke further destructors
        }
    }
};
} // namespace ie
