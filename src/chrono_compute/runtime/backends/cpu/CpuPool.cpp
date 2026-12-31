// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <system_error>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

class CpuPool::Loop {
  public:
    Loop(int64_t count, const std::function<void(int64_t)>& body, int32_t helper_count)
        : m_count(count),
          m_body(body),
          m_helper_count(helper_count)
    {
    }

    void Run()
    {
        try
        {
            for (int64_t index = m_next++; index < m_count; index = m_next++)
                m_body(index);
        }
        catch (...)
        {
            m_next = m_count;
            const std::lock_guard<std::mutex> lock(m_mutex);
            if (!m_error)
                m_error = std::current_exception();
        }
    }

    void ReleaseHelpers(int32_t helper_count)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_helper_count -= helper_count;
        if (m_helper_count == 0)
            m_finished.notify_one();
    }

    void Finish()
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_finished.wait(lock, [this] { return m_helper_count == 0; });
        if (m_error)
            std::rethrow_exception(m_error);
    }

  private:
    const int64_t m_count;
    const std::function<void(int64_t)>& m_body;

    std::atomic<int64_t> m_next = 0;

    std::mutex m_mutex;
    std::condition_variable m_finished;
    int32_t m_helper_count;
    std::exception_ptr m_error;
};

CpuPool::CpuPool(int32_t thread_count)
    : m_helper_count(std::max(thread_count - 1, 0))
{
}

CpuPool::~CpuPool()
{
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_is_stopping = true;
    }
    m_ready.notify_all();

    for (std::thread& worker : m_workers)
        worker.join();
}

int32_t CpuPool::GetThreadCount() const
{
    return m_helper_count + 1;
}

void CpuPool::ParallelFor(int64_t count, const std::function<void(int64_t)>& body)
{
    const int32_t helper_count =
        static_cast<int32_t>(std::clamp<int64_t>(count - 1, 0, m_helper_count));
    if (helper_count == 0)
    {
        for (int64_t index = 0; index < count; ++index)
            body(index);
        return;
    }

    Loop loop(count, body, helper_count);
    AddHelpers(loop, helper_count);
    loop.Run();
    CancelHelpers(loop);
    loop.Finish();
}

void CpuPool::StartWorkers()
{
    try
    {
        while (m_workers.size() < static_cast<size_t>(m_helper_count))
            m_workers.emplace_back([this] { RunWorker(); });
    }
    catch (const std::system_error& error)
    {
        throw DriverError(
            "Only {} of {} CPU worker threads started, {}",
            m_workers.size(),
            m_helper_count,
            error.what()
        );
    }
}

void CpuPool::AddHelpers(Loop& loop, int32_t helper_count)
{
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        StartWorkers();
        m_waiting.insert(m_waiting.end(), static_cast<size_t>(helper_count), &loop);
        m_waiting_count = m_waiting.size();
    }
    for (int32_t helper = 0; helper < helper_count; ++helper)
        m_ready.notify_one();
}

void CpuPool::CancelHelpers(Loop& loop)
{
    int32_t canceled_count = 0;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        const auto canceled = std::remove(m_waiting.begin(), m_waiting.end(), &loop);
        canceled_count = static_cast<int32_t>(m_waiting.end() - canceled);
        m_waiting.erase(canceled, m_waiting.end());
        m_waiting_count = m_waiting.size();
    }
    loop.ReleaseHelpers(canceled_count);
}

void CpuPool::RunWorker()
{
    while (true)
    {
        SpinUntilWaiting();

        std::unique_lock<std::mutex> lock(m_mutex);
        m_ready.wait(lock, [this] { return m_is_stopping || !m_waiting.empty(); });
        if (m_is_stopping)
            return;

        Loop& loop = *m_waiting.front();
        m_waiting.pop_front();
        m_waiting_count = m_waiting.size();
        lock.unlock();

        loop.Run();
        loop.ReleaseHelpers(1);
    }
}

void CpuPool::SpinUntilWaiting() const
{
    constexpr std::chrono::microseconds spin_time(50);
    const auto deadline = std::chrono::steady_clock::now() + spin_time;
    while (m_waiting_count == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
}

}  // namespace chrono_compute
