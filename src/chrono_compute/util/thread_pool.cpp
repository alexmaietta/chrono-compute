// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/thread_pool.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <string>
#include <system_error>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"

namespace chrono_compute::util {
namespace {

constexpr const char* kThreadsVariable = "CHRONO_COMPUTE_CPU_THREADS";
constexpr unsigned kMaxThreads = 4096;
constexpr auto kSpinBudget = std::chrono::microseconds(50);

template <class Ready> void SpinBrieflyUntil(const Ready& ready) {
    const auto deadline = std::chrono::steady_clock::now() + kSpinBudget;
    while (!ready() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
}

} // namespace

ThreadPool::ThreadPool(unsigned threads) : m_size(std::max(threads, 1u)) {}

ThreadPool::~ThreadPool() {
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_stopping = true;
    }
    m_ready.notify_all();

    for (std::thread& worker : m_workers) {
        worker.join();
    }
}

unsigned ThreadPool::DefaultThreads() {
    const std::string chosen = ReadEnvironmentVariable(kThreadsVariable);
    if (chosen.empty()) {
        const unsigned cores = std::thread::hardware_concurrency();
        const unsigned coresBesidesCaller = cores > 1 ? cores - 1 : 1;
        return coresBesidesCaller;
    }

    unsigned threads = 0;
    const char* end = chosen.data() + chosen.size();
    const auto [parsedEnd, error] = std::from_chars(chosen.data(), end, threads);
    const bool valid =
        error == std::errc() && parsedEnd == end && threads >= 1 && threads <= kMaxThreads;
    if (!valid) {
        throw Error(fmt::format("{} is \"{}\"; it must be a thread count from 1 to {}",
                                kThreadsVariable, chosen, kMaxThreads));
    }
    return threads;
}

ThreadPool& ThreadPool::Shared() {
    static ThreadPool* const immortal = new ThreadPool();
    return *immortal;
}

JobId ThreadPool::Add(std::function<void()> job) {
    JobId id;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        if (m_workers.empty()) {
            for (unsigned i = 0; i < m_size; ++i) {
                m_workers.emplace_back([this] { RunWorker(); });
            }
        }

        id = JobId(m_nextId++);
        m_jobs.push_back({id, std::move(job)});
        m_queued.store(m_jobs.size(), std::memory_order_release);
    }
    m_ready.notify_one();
    return id;
}

std::function<void()> ThreadPool::Take(JobId id) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto found =
        std::find_if(m_jobs.begin(), m_jobs.end(), [id](const Job& job) { return job.id == id; });
    if (found == m_jobs.end()) {
        return {};
    }

    std::function<void()> taken = std::move(found->run);
    m_jobs.erase(found);
    m_queued.store(m_jobs.size(), std::memory_order_release);
    return taken;
}

bool ThreadPool::Cancel(JobId id) {
    return bool(Take(id));
}

void ThreadPool::RunWorker() {
    for (;;) {
        SpinBrieflyUntil([this] { return m_queued.load(std::memory_order_acquire) > 0; });

        Job job;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_ready.wait(lock, [this] { return m_stopping || !m_jobs.empty(); });
            if (m_jobs.empty()) {
                return;
            }

            job = std::move(m_jobs.front());
            m_jobs.pop_front();
            m_queued.store(m_jobs.size(), std::memory_order_release);
        }
        RunLoggingExceptions("a thread pool job", job.run);
    }
}

} // namespace chrono_compute::util
