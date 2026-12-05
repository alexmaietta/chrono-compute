// SPDX-License-Identifier: BSD-3-Clause
#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"
#include "chrono_compute/util/retirement.h"
#include "support/support.h"

namespace chrono_compute::util {
namespace {

TEST(RetirementTest, ReleasesImmediatelyWithoutPins) {
    Retirement retirement;
    int released = 0;

    retirement.Retire([&] { ++released; });
    retirement.Retire({});

    EXPECT_EQ(released, 1);
    EXPECT_EQ(retirement.DeferredCount(), 0u);
}

TEST(RetirementTest, WaitsForEveryPinThatMightSeeTheResource) {
    Retirement retirement;
    retirement.SetGeneration(1);
    const uint64_t first = retirement.Pin();
    retirement.SetGeneration(2);
    const uint64_t second = retirement.Pin();
    EXPECT_EQ(first, 1u);
    EXPECT_EQ(second, 2u);

    std::vector<int> released;
    retirement.Retire([&] { released.push_back(2); });
    retirement.SetGeneration(3);
    retirement.Retire([&] { released.push_back(3); });
    EXPECT_EQ(retirement.DeferredCount(), 2u);

    retirement.Drain();
    EXPECT_TRUE(released.empty());

    retirement.Unpin(first);
    retirement.Drain();
    EXPECT_TRUE(released.empty());

    retirement.Unpin(second);
    retirement.Drain();
    EXPECT_EQ(released, (std::vector<int>{2, 3}));
    EXPECT_EQ(retirement.DeferredCount(), 0u);
}

TEST(RetirementTest, KeepsUnfinishedWorkVisible) {
    Retirement retirement;
    retirement.SetGeneration(5);
    const uint64_t pinned = retirement.Pin();
    bool finished = false;
    retirement.Unpin(pinned, [&] { return finished; });
    EXPECT_TRUE(retirement.IsVisible(5));
    EXPECT_FALSE(retirement.IsVisible(6));

    int released = 0;
    retirement.Retire([&] { ++released; });
    retirement.Drain();
    EXPECT_EQ(released, 0);

    finished = true;
    EXPECT_FALSE(retirement.IsVisible(0));
    retirement.Drain();
    EXPECT_EQ(released, 1);
}

TEST(RetirementTest, RejectsUnpinningAnUnpinnedGeneration) {
    Retirement retirement;
    EXPECT_THROW(retirement.Unpin(3), Error);
}

TEST(RetirementTest, RejectsGenerationsThatMoveBack) {
    Retirement retirement;
    retirement.SetGeneration(4);
    retirement.SetGeneration(4);

    EXPECT_THROW(retirement.SetGeneration(3), Error);
    EXPECT_EQ(retirement.Generation(), 4u);
}

TEST(RetirementTest, ReleasesEverythingOnceConcurrentReadersFinish) {
    Retirement retirement;
    std::atomic<int> released{0};
    std::atomic<bool> stop{false};

    constexpr int kReaders = 4;
    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int t = 0; t < kReaders; ++t) {
        readers.emplace_back([&] {
            while (!stop.load()) {
                const uint64_t pinned = retirement.Pin();
                retirement.IsVisible(pinned);
                retirement.Unpin(pinned);
            }
        });
    }

    for (uint64_t generation = 1; generation <= 2000; ++generation) {
        retirement.SetGeneration(generation);
        retirement.Retire([&released] { released.fetch_add(1); });
        retirement.Drain();
    }
    stop = true;
    for (std::thread& reader : readers) {
        reader.join();
    }

    retirement.Drain();
    EXPECT_EQ(released.load(), 2000);
    EXPECT_EQ(retirement.DeferredCount(), 0u);
}

TEST(RetirementTest, LogsReleasesThatThrowAndRunsTheRest) {
    const test::CapturedLog log(LogLevel::Error);
    Retirement retirement;
    int released = 0;

    retirement.Retire([] { throw std::runtime_error("broken immediate release"); });
    const uint64_t pinned = retirement.Pin();
    retirement.Retire([] { throw std::runtime_error("broken deferred release"); });
    retirement.Retire([&] { ++released; });
    retirement.Unpin(pinned);
    retirement.Drain();

    EXPECT_EQ(released, 1);
    ASSERT_EQ(log.Messages().size(), 2u);
    EXPECT_NE(log.Messages()[0].second.find("broken immediate release"), std::string::npos);
    EXPECT_NE(log.Messages()[1].second.find("broken deferred release"), std::string::npos);
}

} // namespace
} // namespace chrono_compute::util
