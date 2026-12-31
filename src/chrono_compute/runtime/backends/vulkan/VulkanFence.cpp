// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanFence.h"

#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanSharing.h"

namespace chrono_compute {

namespace {

VulkanHandle<VkSemaphore> CreateTimeline(const VulkanContext& context)
{
    VkExportSemaphoreCreateInfo exported = {};
    exported.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exported.handleTypes = shared_semaphore_type;

    VkSemaphoreTypeCreateInfo type = {};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    if (context.GetSharedPool())
        type.pNext = &exported;

    VkSemaphoreCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    info.pNext = &type;

    const VkDevice device = context.GetDevice();
    VkSemaphore timeline = VK_NULL_HANDLE;
    Check(vkCreateSemaphore(device, &info, nullptr, &timeline), "Creating a timeline semaphore");
    return {device, timeline, vkDestroySemaphore};
}

}  // namespace

VulkanFence::VulkanFence(std::shared_ptr<const VulkanContext> context)
    : m_context(std::move(context)),
      m_timeline(CreateTimeline(*m_context))
{
}

uint64_t VulkanFence::GetCompletedValue() const
{
    uint64_t completed = 0;
    const VkResult result =
        vkGetSemaphoreCounterValue(m_context->GetDevice(), m_timeline.Get(), &completed);
    Check(result, "Reading a timeline semaphore");
    return completed;
}

bool VulkanFence::WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const
{
    const VkSemaphore timeline = m_timeline.Get();
    VkSemaphoreWaitInfo wait = {};
    wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait.semaphoreCount = 1;
    wait.pSemaphores = &timeline;
    wait.pValues = &value;

    const VkResult result =
        vkWaitSemaphores(m_context->GetDevice(), &wait, static_cast<uint64_t>(timeout.count()));
    if (result == VK_TIMEOUT)
        return false;

    Check(result, "Waiting for a timeline semaphore");
    return true;
}

void VulkanFence::Signal(uint64_t value)
{
    VkSemaphoreSignalInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    info.semaphore = m_timeline.Get();
    info.value = value;
    Check(vkSignalSemaphore(m_context->GetDevice(), &info), "Signaling a timeline semaphore");
}

SharedHandle VulkanFence::Share() const
{
    if (!m_context->GetSharedPool())
        throw UnsupportedError(
            "{} cannot share its fences with other APIs", m_context->GetDeviceName()
        );

    const std::lock_guard<std::mutex> lock(m_shared_mutex);
    if (!m_shared)
        m_shared.emplace(ExportSemaphore(m_context->GetDevice(), m_timeline.Get()));
    return m_shared->Duplicate();
}

VkSemaphore VulkanFence::GetHandle() const
{
    return m_timeline.Get();
}

}  // namespace chrono_compute
