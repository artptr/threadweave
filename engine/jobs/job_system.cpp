#include "jobs/job_system.hpp"

#include "core/assert.hpp"

#include <algorithm>

namespace tw {

JobSystem::JobSystem(unsigned threads) {
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    workers_.reserve(threads - 1);
    for (unsigned i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_main(); });
}

JobSystem::~JobSystem() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    wake_cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void JobSystem::drain(Batch& b) {
    for (;;) {
        const u32 chunk = b.next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= b.chunks) return;
        const u32 begin = chunk * b.grain;
        const u32 end = std::min(b.count, begin + b.grain);
        b.invoke(b.ctx, chunk, begin, end);
    }
}

void JobSystem::run(Batch& batch) {
    if (workers_.empty() || batch.chunks == 1) {
        drain(batch);
        return;
    }
    {
        std::lock_guard lock(mutex_);
        TW_CHECK(current_ == nullptr && "parallel_for is not reentrant");
        current_ = &batch;
        ++generation_;
    }
    wake_cv_.notify_all();

    drain(batch);

    // Every chunk has been claimed. Wait for workers still executing theirs, then retire the
    // batch under the lock so late wakers observe current_ == nullptr and never touch it.
    std::unique_lock lock(mutex_);
    done_cv_.wait(lock, [this] { return busy_ == 0; });
    current_ = nullptr;
}

void JobSystem::worker_main() {
    u64 seen = 0;
    std::unique_lock lock(mutex_);
    for (;;) {
        wake_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        Batch* batch = current_;
        if (!batch) continue;
        ++busy_;
        lock.unlock();

        drain(*batch);

        lock.lock();
        if (--busy_ == 0) done_cv_.notify_one();
    }
}

} // namespace tw
