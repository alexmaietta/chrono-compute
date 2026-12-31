// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanQueue.h"

#include <memory>
#include <mutex>
#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanCommandList.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanFence.h"

namespace chrono_compute {

VulkanQueue::VulkanQueue(
    std::shared_ptr<const VulkanContext> context,
    VulkanSharedQueue& queue,
    const QueueDesc& desc
)
    : m_context(std::move(context)),
      m_queue(queue),
      m_kind(desc.kind),
      m_access(desc.access)
{
}

QueueKind VulkanQueue::GetKind() const
{
    return m_kind;
}

QueueAccess VulkanQueue::GetAccess() const
{
    return m_access;
}

int VulkanQueue::GetPriority() const
{
    return m_queue.priority;
}

void VulkanQueue::Wait(const IFence& fence, uint64_t value)
{
    m_wait_semaphores.push_back(static_cast<const VulkanFence&>(fence).GetHandle());
    m_wait_values.push_back(value);
}

void VulkanQueue::Submit(ICommandList& commands, IFence& fence, uint64_t signal_value)
{
    auto& list = static_cast<VulkanCommandList&>(commands);
    const VkCommandBuffer command_buffer = list.Close();
    const std::vector<VkPipelineStageFlags> wait_stages(
        m_wait_semaphores.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
    );
    const uint32_t wait_count = static_cast<uint32_t>(m_wait_semaphores.size());

    std::vector<VkSemaphore> signals = {static_cast<VulkanFence&>(fence).GetHandle()};
    signals.insert(signals.end(), m_signal_semaphores.begin(), m_signal_semaphores.end());
    std::vector<uint64_t> signal_values(signals.size());
    signal_values.front() = signal_value;
    const uint32_t signal_count = static_cast<uint32_t>(signals.size());

    VkTimelineSemaphoreSubmitInfo timeline_values = {};
    timeline_values.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_values.waitSemaphoreValueCount = wait_count;
    timeline_values.pWaitSemaphoreValues = m_wait_values.data();
    timeline_values.signalSemaphoreValueCount = signal_count;
    timeline_values.pSignalSemaphoreValues = signal_values.data();

    VkSubmitInfo submit = {};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.pNext = &timeline_values;
    submit.waitSemaphoreCount = wait_count;
    submit.pWaitSemaphores = m_wait_semaphores.data();
    submit.pWaitDstStageMask = wait_stages.data();
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer;
    submit.signalSemaphoreCount = signal_count;
    submit.pSignalSemaphores = signals.data();
    {
        const std::lock_guard<std::mutex> lock(m_queue.submit_mutex);
        Check(vkQueueSubmit(m_queue.handle, 1, &submit, VK_NULL_HANDLE), "Submitting commands");
    }
    list.MarkSubmitted();

    m_wait_semaphores.clear();
    m_wait_values.clear();
    m_signal_semaphores.clear();
}

void VulkanQueue::WaitSemaphore(VkSemaphore semaphore)
{
    m_wait_semaphores.push_back(semaphore);
    m_wait_values.push_back(0);
}

void VulkanQueue::SignalSemaphore(VkSemaphore semaphore)
{
    m_signal_semaphores.push_back(semaphore);
}

VkResult VulkanQueue::Present(const VkPresentInfoKHR& info)
{
    const std::lock_guard<std::mutex> lock(m_queue.submit_mutex);
    return vkQueuePresentKHR(m_queue.handle, &info);
}

void VulkanQueue::WaitIdle()
{
    const std::lock_guard<std::mutex> lock(m_queue.submit_mutex);
    WaitForSubmissions();
    Check(vkQueueWaitIdle(m_queue.handle), "Waiting for a queue to go idle");
}

void VulkanQueue::WaitForSubmissions() const
{
    constexpr uint64_t finished = 1;
    auto fence = std::make_unique<VulkanFence>(m_context);
    const VkSemaphore timeline = fence->GetHandle();

    VkTimelineSemaphoreSubmitInfo values = {};
    values.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    values.signalSemaphoreValueCount = 1;
    values.pSignalSemaphoreValues = &finished;

    VkSubmitInfo submit = {};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.pNext = &values;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &timeline;
    Check(vkQueueSubmit(m_queue.handle, 1, &submit, VK_NULL_HANDLE), "Submitting a queue marker");

    try
    {
        fence->Wait(finished);
    }
    catch (const DeviceLostError&)
    {
        static_cast<void>(fence.release());
        throw;
    }
}

VulkanSharedQueue& VulkanQueue::GetSharedQueue() const
{
    return m_queue;
}

}  // namespace chrono_compute
