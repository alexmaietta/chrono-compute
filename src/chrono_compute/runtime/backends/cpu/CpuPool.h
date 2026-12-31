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

namespace chrono_compute {

class CpuPool {
  public:
    explicit CpuPool(int32_t thread_count);
    ~CpuPool();

    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    int32_t GetThreadCount() const;
    void ParallelFor(int64_t count, const std::function<void(int64_t)>& body);

  private:
    class Loop;

    void StartWorkers();
    void AddHelpers(Loop& loop, int32_t helper_count);
    void CancelHelpers(Loop& loop);
    void RunWorker();
    void SpinUntilWaiting() const;

    const int32_t m_helper_count;

    std::mutex m_mutex;
    std::condition_variable m_ready;
    std::deque<Loop*> m_waiting;
    std::atomic<size_t> m_waiting_count = 0;
    bool m_is_stopping = false;

    std::vector<std::thread> m_workers;
};

}  // namespace chrono_compute
