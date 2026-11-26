#include "jobs/job_system.hpp"
#include "test.hpp"

#include <atomic>
#include <vector>

using namespace tw;

TW_TEST(jobs_every_index_visited_once) {
    for (unsigned threads : {1u, 2u, 3u, 8u}) {
        JobSystem js(threads);
        TW_EXPECT(js.thread_count() == threads);
        for (u32 grain : {1u, 7u, 64u, 1000u, 5000u}) {
            std::vector<std::atomic<int>> hits(4099);
            js.parallel_for(4099, grain, [&](u32, u32 b, u32 e) {
                for (u32 i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
            });
            bool ok = true;
            for (auto& h : hits) ok &= h.load() == 1;
            TW_EXPECT(ok);
        }
    }
}

TW_TEST(jobs_chunk_bounds_match_grain) {
    JobSystem js(4);
    const u32 count = 1000, grain = 64;
    std::vector<std::atomic<u32>> begins(JobSystem::chunk_count(count, grain));
    js.parallel_for(count, grain, [&](u32 chunk, u32 b, u32 e) {
        begins[chunk].store(b);
        TW_EXPECT(b == chunk * grain);
        TW_EXPECT(e == (b + grain < count ? b + grain : count));
    });
    TW_EXPECT(begins.size() == 16);
}

TW_TEST(jobs_many_small_dispatches) {
    // Stresses wake/retire handshakes; run under the tsan preset to catch races.
    JobSystem js(6);
    std::atomic<u64> sum{0};
    for (int round = 0; round < 2000; ++round)
        js.parallel_for(64, 4, [&](u32, u32 b, u32 e) {
            u64 local = 0;
            for (u32 i = b; i < e; ++i) local += i;
            sum.fetch_add(local, std::memory_order_relaxed);
        });
    TW_EXPECT(sum.load() == 2000ull * (63ull * 64ull / 2ull));
}

TW_TEST(jobs_empty_range_is_noop) {
    JobSystem js(3);
    bool called = false;
    js.parallel_for(0, 16, [&](u32, u32, u32) { called = true; });
    TW_EXPECT(!called);
}
