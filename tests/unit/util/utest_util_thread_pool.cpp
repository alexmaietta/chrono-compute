// SPDX-License-Identifier: BSD-3-Clause
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

#include <gtest/gtest.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"
#include "chrono_compute/util/thread_pool.h"
#include "support/support.h"

namespace chrono_compute::util {
namespace {

class Gate {
  public:
    void Wait() {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_entered = true;
        m_changed.notify_all();
        m_changed.wait(lock, [this] { return m_open; });
    }

    void WaitUntilEntered() {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_changed.wait(lock, [this] { return m_entered; });
    }

    void Open() {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_open = true;
        m_changed.notify_all();
    }

  private:
    std::mutex m_mutex;
    std::condition_variable m_changed;
    bool m_entered = false;
    bool m_open = false;
};

void WaitFor(const std::function<bool()>& done) {
    while (!done()) {
        std::this_thread::yield();
    }
}

TEST(ThreadPoolTest, LeavesOneCoreForTheCallerByDefault) {
    const test::ScopedEnvironment unset("CHRONO_COMPUTE_CPU_THREADS", std::nullopt);
    const unsigned cores = std::thread::hardware_concurrency();

    EXPECT_EQ(ThreadPool::DefaultThreads(), cores > 1 ? cores - 1 : 1u);
}

TEST(ThreadPoolTest, ReadsTheThreadCountFromTheEnvironment) {
    const test::ScopedEnvironment three("CHRONO_COMPUTE_CPU_THREADS", "3");

    EXPECT_EQ(ThreadPool::DefaultThreads(), 3u);
}

TEST(ThreadPoolTest, RejectsThreadCountsOutOfRange) {
    for (const char* invalid : {"0", "4097", "-2", "3x", "many"}) {
        const test::ScopedEnvironment chosen("CHRONO_COMPUTE_CPU_THREADS", invalid);

        EXPECT_THROW(ThreadPool::DefaultThreads(), Error) << invalid;
    }
}

TEST(ThreadPoolTest, RunsEveryJob) {
    std::atomic<int> done{0};
    {
        ThreadPool pool(4);
        EXPECT_EQ(pool.Size(), 4u);

        for (int i = 0; i < 100; ++i) {
            pool.Add([&done] { done.fetch_add(1); });
        }
    }

    EXPECT_EQ(done.load(), 100);
}

TEST(ThreadPoolTest, KeepsAtLeastOneWorker) {
    const ThreadPool pool(0);

    EXPECT_EQ(pool.Size(), 1u);
}

TEST(ThreadPoolTest, HandsOutDistinctJobIds) {
    ThreadPool pool(1);
    Gate gate;
    const JobId blocker = pool.Add([&gate] { gate.Wait(); });
    gate.WaitUntilEntered();

    const JobId a = pool.Add([] {});
    const JobId b = pool.Add([] {});

    EXPECT_TRUE(blocker && a && b);
    EXPECT_NE(a, b);
    EXPECT_FALSE(JobId());
    EXPECT_FALSE(pool.Cancel(JobId()));
    gate.Open();
}

TEST(ThreadPoolTest, TakesAndCancelsQueuedJobs) {
    ThreadPool pool(1);
    Gate gate;
    pool.Add([&gate] { gate.Wait(); });
    gate.WaitUntilEntered();

    std::atomic<int> runs{0};
    const JobId taken = pool.Add([&runs] { runs += 10; });
    const JobId cancelled = pool.Add([&runs] { runs += 100; });
    pool.Add([&runs] { runs += 1; });

    const std::function<void()> job = pool.Take(taken);
    ASSERT_TRUE(job);
    job();
    EXPECT_EQ(runs.load(), 10);
    EXPECT_FALSE(pool.Take(taken));
    EXPECT_TRUE(pool.Cancel(cancelled));
    EXPECT_FALSE(pool.Cancel(cancelled));

    gate.Open();
    WaitFor([&runs] { return runs.load() == 11; });
}

TEST(ThreadPoolTest, FinishesQueuedJobsBeforeDestruction) {
    std::atomic<int> runs{0};
    {
        ThreadPool pool(1);
        Gate gate;
        pool.Add([&] {
            gate.Wait();
            runs += 1;
        });
        gate.WaitUntilEntered();

        for (int i = 0; i < 10; ++i) {
            pool.Add([&runs] { runs += 100; });
        }
        gate.Open();
    }

    EXPECT_EQ(runs.load(), 1001);
}

TEST(ThreadPoolTest, LogsJobsThatThrowAndKeepsWorking) {
    const test::CapturedLog log(LogLevel::Error);
    std::atomic<int> runs{0};
    {
        ThreadPool pool(1);
        pool.Add([] { throw std::runtime_error("broken job"); });
        pool.Add([] { throw 7; });
        pool.Add([&runs] { runs += 1; });
    }

    EXPECT_EQ(runs.load(), 1);
    ASSERT_EQ(log.Messages().size(), 2u);
    EXPECT_NE(log.Messages()[0].second.find("broken job"), std::string::npos);
    EXPECT_NE(log.Messages()[1].second.find("non-standard"), std::string::npos);
}

TEST(ThreadPoolTest, SharesOnePoolSizedToTheMachine) {
    ThreadPool& shared = ThreadPool::Shared();

    EXPECT_EQ(&shared, &ThreadPool::Shared());
    EXPECT_EQ(shared.Size(), ThreadPool::DefaultThreads());

    std::atomic<bool> ran{false};
    shared.Add([&ran] { ran = true; });
    WaitFor([&ran] { return ran.load(); });
}

} // namespace
} // namespace chrono_compute::util
