// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device::backends::cpu {

class CpuQueue final : public BackendQueue, public BackendTimeline {
  public:
    CpuQueue();
    CpuQueue(const CpuQueue&) = delete;
    CpuQueue& operator=(const CpuQueue&) = delete;
    ~CpuQueue() override;

    BackendTimeline& Timeline() override;
    uint64_t Submit(CommandList commands, std::vector<TimelinePoint> waits) override;
    uint64_t Completed() const override;
    void Wait(uint64_t value) override;

  private:
    struct Submission {
        uint64_t value = 0;
        CommandList commands;
        std::vector<TimelinePoint> waits;
    };

    void Run();
    bool Runnable() const;
    void RunFront(std::unique_lock<std::mutex>& lock);
    void RunSubmission(Submission& submission);
    void ThrowIfFailed() const;

    std::mutex m_mutex;
    std::condition_variable m_changed;
    std::deque<Submission> m_pending;
    uint64_t m_submitted = 0;
    std::atomic<uint64_t> m_completed{0};
    bool m_executing = false;
    std::string m_failure;
    std::atomic<bool> m_failed{false};
    bool m_stopping = false;
    std::thread m_worker;
};

} // namespace chrono_compute::device::backends::cpu
