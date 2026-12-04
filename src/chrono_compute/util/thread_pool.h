// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

class JobId {
  public:
    constexpr JobId() = default;

    constexpr explicit operator bool() const {
        return m_value != 0;
    }

    friend constexpr bool operator==(JobId a, JobId b) {
        return a.m_value == b.m_value;
    }

    friend constexpr bool operator!=(JobId a, JobId b) {
        return a.m_value != b.m_value;
    }

  private:
    friend class ThreadPool;

    constexpr explicit JobId(uint64_t value) : m_value(value) {}

    uint64_t m_value = 0;
};

class CHRONO_COMPUTE_UTIL_API ThreadPool {
  public:
    explicit ThreadPool(unsigned threads = DefaultThreads());

    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    static unsigned DefaultThreads();

    static ThreadPool& Shared();

    unsigned Size() const {
        return m_size;
    }

    JobId Add(std::function<void()> job);

    std::function<void()> Take(JobId id);

    bool Cancel(JobId id);

  private:
    struct Job {
        JobId id;
        std::function<void()> run;
    };

    void RunWorker();

    const unsigned m_size;

    std::mutex m_mutex;
    std::condition_variable m_ready;
    std::atomic<size_t> m_queued{0};

    uint64_t m_nextId = 1;
    std::deque<Job> m_jobs;
    std::vector<std::thread> m_workers;
    bool m_stopping = false;
};

} // namespace chrono_compute::util
