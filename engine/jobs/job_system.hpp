#pragma once

#include "core/types.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace tw {

// Fork-join thread pool tuned for data-parallel frame stages.
//
// A parallel_for splits [0, count) into fixed-size chunks; workers and the calling thread pull
// chunk indices from one shared atomic counter (dynamic load balancing, no per-task queue nodes,
// no allocation). The call blocks until every chunk has run.
//
// Contract:
//  * parallel_for must be called from one thread at a time (normally the main thread).
//  * Nested parallel_for from inside a chunk is not supported.
//  * Chunk boundaries depend only on (count, grain), never on the thread count, so code that
//    writes results per chunk stays deterministic across machines.
class JobSystem {
public:
    // threads = total threads that execute work, including the caller. 0 = hardware concurrency.
    explicit JobSystem(unsigned threads = 0);
    ~JobSystem();

    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;

    unsigned thread_count() const { return static_cast<unsigned>(workers_.size()) + 1; }

    static constexpr u32 chunk_count(u32 count, u32 grain) {
        return grain == 0 ? 0 : (count + grain - 1) / grain;
    }

    // fn(u32 chunk_index, u32 begin, u32 end)
    template <class F>
    void parallel_for(u32 count, u32 grain, F&& fn) {
        using Fn = std::remove_reference_t<F>;
        if (count == 0) return;
        if (grain == 0) grain = 1;
        Batch batch;
        batch.invoke = [](void* ctx, u32 chunk, u32 begin, u32 end) {
            (*static_cast<Fn*>(ctx))(chunk, begin, end);
        };
        batch.ctx = const_cast<void*>(static_cast<const void*>(&fn));
        batch.count = count;
        batch.grain = grain;
        batch.chunks = chunk_count(count, grain);
        run(batch);
    }

private:
    struct Batch {
        void (*invoke)(void*, u32, u32, u32) = nullptr;
        void* ctx = nullptr;
        u32 count = 0;
        u32 grain = 0;
        u32 chunks = 0;
        alignas(kCacheLine) std::atomic<u32> next_chunk{0};
    };

    void run(Batch& batch);
    static void drain(Batch& batch);
    void worker_main();

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_cv_;
    std::condition_variable done_cv_;
    Batch* current_ = nullptr; // guarded by mutex_
    u64 generation_ = 0;       // guarded by mutex_
    unsigned busy_ = 0;        // workers currently inside current_, guarded by mutex_
    bool stop_ = false;        // guarded by mutex_
};

} // namespace tw
