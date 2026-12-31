// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"

namespace chrono_compute {

class VulkanQueue : public IQueue {
  public:
    VulkanQueue(
        std::shared_ptr<const VulkanContext> context,
        VulkanSharedQueue& queue,
        const QueueDesc& desc
    );

    QueueKind GetKind() const override;
    int GetPriority() const override;
    QueueAccess GetAccess() const override;

    void Wait(const IFence& fence, uint64_t value) override;
    void Submit(ICommandList& commands, IFence& fence, uint64_t signal_value) override;

    void WaitSemaphore(VkSemaphore semaphore);
    void SignalSemaphore(VkSemaphore semaphore);
    VkResult Present(const VkPresentInfoKHR& info);
    void WaitIdle();

    VulkanSharedQueue& GetSharedQueue() const;

  private:
    void WaitForSubmissions() const;

    std::shared_ptr<const VulkanContext> m_context;
    VulkanSharedQueue& m_queue;
    QueueKind m_kind;
    QueueAccess m_access;

    std::vector<VkSemaphore> m_wait_semaphores;
    std::vector<uint64_t> m_wait_values;
    std::vector<VkSemaphore> m_signal_semaphores;
};

}  // namespace chrono_compute
