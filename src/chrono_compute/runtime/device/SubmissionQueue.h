// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/ISwapchain.h"

namespace chrono_compute {

class DeviceHealth;
class KernelReports;
struct DeviceState;

using RetainedResources = std::vector<std::shared_ptr<const void>>;

struct Submission {
    uint64_t value;
    RetainedResources retained;
};

class SubmissionQueue {
  public:
    SubmissionQueue(const DeviceState& device, std::unique_ptr<IQueue> queue);

    IQueue& GetBackend() const;
    uint64_t GetCompletedValue() const;
    uint64_t GetSubmittedValue() const;
    FenceMark GetMark(uint64_t value) const;

    void Submit(ICommandList& commands, RetainedResources retained);
    void WaitOnQueue(const FenceMark& mark);
    void WaitOnHost(uint64_t value) const;
    void Acquire(ISwapchain& swapchain);
    void Present(ISwapchain& swapchain);

    void ReleaseCompleted(uint64_t completed_value);
    std::vector<Submission> TakeCompleted();
    void DeliverReports();

  private:
    std::shared_ptr<KernelReports> m_reports;
    std::shared_ptr<DeviceHealth> m_health;
    std::unique_ptr<IQueue> m_queue;
    std::shared_ptr<IFence> m_fence;
    uint64_t m_submitted = 0;
    std::deque<Submission> m_in_flight;
    std::vector<Submission> m_completed;
};

}  // namespace chrono_compute
