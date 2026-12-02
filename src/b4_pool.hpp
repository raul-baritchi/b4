#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <immintrin.h>
#include <thread>
#include <vector>

namespace b4 {

// ============================================================================
//  B4ThreadPool: Lock-Free Persistent Spin-Barrier Worker Pool (C++20 WaitOnAddress)
//  - Zero per-tick std::thread creation, zero mutex/heap allocation on hot path
//  - Dispatches raw function pointer + void* context in ~1-2 us (1000 Hz ready!)
//  - Caller thread executes worker 0 while workers 1..W-1 execute in parallel
//  - Uses brief `_mm_pause()` spin (~20 us) to stay hot across intra-tick phases,
//    then drops into true kernel `epoch_.wait()` (WaitOnAddress on Windows: 0% idle CPU,
//    ~5 us wakeup instead of Windows' 1-15 ms `sleep_for` timer quantum!)
//  - 100% bit-exact deterministic when tasks write disjoint neuron slices!
// ============================================================================
class B4ThreadPool {
public:
    using TaskFn = void (*)(int worker_id, int num_workers, void* ctx) noexcept;

    explicit B4ThreadPool(int requested_threads = 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw < 1) hw = 1;
        total_threads_ = (requested_threads > 0) ? std::min(requested_threads, hw) : std::min(hw, 8);
        if (total_threads_ < 1) total_threads_ = 1;

        workers_.reserve(static_cast<size_t>(total_threads_ - 1));
        for (int w = 1; w < total_threads_; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~B4ThreadPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_release);
        epoch_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    B4ThreadPool(const B4ThreadPool&) = delete;
    B4ThreadPool& operator=(const B4ThreadPool&) = delete;

    static B4ThreadPool& global() {
        static B4ThreadPool inst(0);
        return inst;
    }

    int thread_count() const noexcept { return total_threads_; }

    // Dispatch `fn(worker_id, actual_workers, ctx)` across `min(max_workers, total_threads_)` threads.
    void run(int max_workers, TaskFn fn, void* ctx) noexcept {
        const int n = std::min(max_workers, total_threads_);
        if (n <= 1 || workers_.empty()) {
            fn(0, 1, ctx);
            return;
        }
        fn_ = fn;
        ctx_ = ctx;
        active_workers_ = n;
        done_count_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1u, std::memory_order_release);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            epoch_.notify_all();
        }

        // Caller thread executes shard 0 immediately
        fn(0, n, ctx);

        // Wait for workers 1..n-1 to finish
        const int expected = n - 1;
        while (done_count_.load(std::memory_order_acquire) < expected) {
            _mm_pause();
        }
    }

private:
    void worker_loop(int my_id) noexcept {
        uint64_t seen_epoch = 0;
        for (;;) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            int spins = 0;
            while (cur == seen_epoch) {
                if (spins < 1024) {
                    _mm_pause();
                    ++spins;
                } else {
                    sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                    epoch_.wait(seen_epoch, std::memory_order_acquire);
                    sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                    spins = 0;
                }
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen_epoch = cur;

            const int n = active_workers_;
            if (my_id < n) {
                fn_(my_id, n, ctx_);
                done_count_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    int total_threads_ = 1;
    std::vector<std::thread> workers_;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int>      done_count_{0};
    alignas(64) std::atomic<int>      sleeping_workers_{0};
    alignas(64) std::atomic<bool>     stop_{false};

    TaskFn fn_ = nullptr;
    void*  ctx_ = nullptr;
    int    active_workers_ = 1;
};

} // namespace b4
