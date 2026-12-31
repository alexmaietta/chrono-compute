// SPDX-License-Identifier: BSD-3-Clause

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"

using namespace chrono_compute;

namespace {

void MeetOtherThread(std::atomic<int32_t>& arrived_count)
{
    ++arrived_count;
    while (arrived_count < 2)
        std::this_thread::yield();
}

}  // namespace

class BACKENDS_cpu_pool : public testing::TestWithParam<int32_t> {
  public:
    BACKENDS_cpu_pool()
        : pool(GetParam())
    {
    }

    CpuPool pool;
};

INSTANTIATE_TEST_SUITE_P(
    threads,
    BACKENDS_cpu_pool,
    testing::Values(1, 4),
    testing::PrintToStringParamName()
);

TEST_P(BACKENDS_cpu_pool, runs_every_index_once)
{
    for (int32_t round = 0; round < 100; ++round)
    {
        std::vector<int32_t> counts(50);
        pool.ParallelFor(50, [&](int64_t index) { ++counts[index]; });
        ASSERT_EQ(counts, std::vector<int32_t>(50, 1)) << "round " << round;
    }
}

TEST_P(BACKENDS_cpu_pool, nests_loops)
{
    std::atomic<int32_t> total = 0;
    pool.ParallelFor(8, [&](int64_t) { pool.ParallelFor(8, [&](int64_t) { ++total; }); });
    EXPECT_EQ(total, 64);
}

TEST_P(BACKENDS_cpu_pool, serves_several_callers_at_once)
{
    constexpr int32_t caller_count = 4;
    constexpr int32_t round_count = 50;
    constexpr int32_t loop_size = 20;

    std::atomic<int32_t> total = 0;
    std::vector<std::thread> callers;
    for (int32_t caller = 0; caller < caller_count; ++caller)
        callers.emplace_back([&] {
            for (int32_t round = 0; round < round_count; ++round)
                pool.ParallelFor(loop_size, [&](int64_t) { ++total; });
        });
    for (std::thread& caller : callers)
        caller.join();

    EXPECT_EQ(total, caller_count * round_count * loop_size);
}

TEST_P(BACKENDS_cpu_pool, passes_errors_to_the_caller_and_keeps_working)
{
    const auto fail_once = [](int64_t index) {
        if (index == 3)
            throw std::runtime_error("failed");
    };
    EXPECT_THROW(pool.ParallelFor(8, fail_once), std::runtime_error);

    std::atomic<int32_t> total = 0;
    pool.ParallelFor(8, [&](int64_t) { ++total; });
    EXPECT_EQ(total, 8);
}

TEST(BACKENDS_cpu_pool_errors, reports_the_first_error)
{
    CpuPool pool(2);
    const std::thread::id caller = std::this_thread::get_id();
    std::atomic<int32_t> loop_arrivals = 0;
    std::atomic<int32_t> nested_arrivals = 0;

    const auto fail_after_the_worker = [&](int64_t) {
        MeetOtherThread(loop_arrivals);
        if (std::this_thread::get_id() != caller)
            throw std::runtime_error("first");

        pool.ParallelFor(2, [&](int64_t) { MeetOtherThread(nested_arrivals); });
        throw std::runtime_error("second");
    };

    try
    {
        pool.ParallelFor(2, fail_after_the_worker);
        FAIL() << "The loop hid its errors";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_EQ(error.what(), std::string("first"));
    }
}
