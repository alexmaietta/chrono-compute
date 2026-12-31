// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanDevice.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanBuffer.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanCommandList.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanFence.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanKernel.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanQueue.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanStorageTexture.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanSwapchain.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTimestamp.h"

namespace chrono_compute {

VulkanDevice::VulkanDevice(std::shared_ptr<const VulkanContext> context, DeviceInfo info)
    : m_context(std::move(context)),
      m_info(std::move(info)),
      m_samplers(m_context)
{
    if (m_info.supports_ray_tracing)
        m_ray_tracing.emplace(m_context);
}

const DeviceInfo& VulkanDevice::GetInfo() const
{
    return m_info;
}

size_t VulkanDevice::GetFreeMemory() const
{
    return MeasureFreeMemory(m_context->GetPhysicalDevice());
}

std::optional<MemoryPools> VulkanDevice::MeasureMemoryPools() const
{
    const VkPhysicalDeviceMemoryProperties* memory = nullptr;
    vmaGetMemoryProperties(m_context->GetAllocator(), &memory);
    VmaTotalStatistics statistics;
    vmaCalculateStatistics(m_context->GetAllocator(), &statistics);

    MemoryPools pools;
    for (uint32_t index = 0; index < memory->memoryHeapCount; ++index)
    {
        if ((memory->memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        const VmaDetailedStatistics& heap = statistics.memoryHeap[index];
        pools.reserved_size += heap.statistics.blockBytes;
        pools.allocated_size += heap.statistics.allocationBytes;
        pools.gap_count += heap.unusedRangeCount;
        if (heap.unusedRangeCount > 0)
            pools.largest_gap = std::max<size_t>(pools.largest_gap, heap.unusedRangeSizeMax);
    }
    return pools;
}

std::optional<std::vector<MemoryUse>> VulkanDevice::ListDriverMemory() const
{
    if (!m_context->ReportsDriverMemory())
        return std::nullopt;
    return m_context->GetDriverMemory().ListUses();
}

std::unique_ptr<IQueue> VulkanDevice::CreateQueue(const QueueDesc& desc)
{
    const std::lock_guard<std::mutex> lock(m_queue_mutex);
    VulkanSharedQueue& queue = ChooseQueue(desc);
    ++m_queue_users[&queue];
    if (desc.access == QueueAccess::Exclusive)
        m_exclusive_queues.insert(&queue);
    return std::make_unique<VulkanQueue>(m_context, queue, desc);
}

std::unique_ptr<ICommandList> VulkanDevice::CreateCommandList(
    QueueKind kind,
    CommandListUsage usage
)
{
    return std::make_unique<VulkanCommandList>(m_context, kind, usage);
}

std::unique_ptr<IFence> VulkanDevice::CreateFence()
{
    return std::make_unique<VulkanFence>(m_context);
}

std::unique_ptr<ITimestamp> VulkanDevice::CreateTimestamp()
{
    return std::make_unique<VulkanTimestamp>(m_context);
}

std::unique_ptr<IBuffer> VulkanDevice::CreateBuffer(const BufferDesc& desc)
{
    const bool is_device_local = desc.memory_type == MemoryType::DeviceLocal;
    const VulkanSharing sharing =
        is_device_local ? VulkanSharing::Shareable : VulkanSharing::Private;
    return std::make_unique<VulkanBuffer>(m_context, desc, m_context->GetBufferUsage(), sharing);
}

std::unique_ptr<IKernel> VulkanDevice::CreateKernel(const KernelCode& code)
{
    return std::make_unique<VulkanKernel>(m_context, code);
}

std::unique_ptr<IGraphicsPipeline> VulkanDevice::CreateGraphicsPipeline(
    const GraphicsPipelineDesc& desc
)
{
    if (!m_context->HasGraphics())
        throw UnsupportedError("{} cannot draw", m_info.name);
    return std::make_unique<VulkanGraphicsPipeline>(m_context, desc);
}

std::unique_ptr<ISwapchain> VulkanDevice::CreateSwapchain(const SwapchainDesc& desc)
{
    if (!m_context->HasPresentation())
        throw UnsupportedError("{} cannot present to a surface", m_info.name);
    return std::make_unique<VulkanSwapchain>(m_context, desc);
}

std::unique_ptr<ITexture> VulkanDevice::CreateTexture(const TextureDesc& desc)
{
    return std::make_unique<VulkanTexture>(m_context, desc);
}

std::unique_ptr<ISampledTexture> VulkanDevice::CreateSampledTexture(
    const ITexture& texture,
    const SamplerDesc& desc
)
{
    return std::make_unique<VulkanSampledTexture>(
        *m_context, texture, desc, m_samplers.FindSampler(desc)
    );
}

std::unique_ptr<IStorageTexture> VulkanDevice::CreateStorageTexture(const ITexture& texture)
{
    return std::make_unique<VulkanStorageTexture>(*m_context, texture);
}

void VulkanDevice::BindIndexFaults(const IBuffer& block)
{
    const auto& buffer = static_cast<const VulkanBuffer&>(block);
    m_context->GetDescriptorTable().BindIndexFaults({buffer.GetHandle(), 0, buffer.GetSize()});
}

IRayTracing& VulkanDevice::GetRayTracing()
{
    if (!m_ray_tracing)
        throw UnsupportedError("{} has no ray tracing", m_info.name);
    return *m_ray_tracing;
}

const VulkanContext& VulkanDevice::GetContext() const
{
    return *m_context;
}

const std::shared_ptr<const VulkanContext>& VulkanDevice::GetSharedContext() const
{
    return m_context;
}

VulkanSharedQueue& VulkanDevice::ChooseQueue(const QueueDesc& desc)
{
    std::vector<VulkanSharedQueue*> candidates =
        m_context->ListQueues(m_context->GetQueueFamily(desc.kind));
    const auto is_held = [&](const VulkanSharedQueue* queue) {
        const bool is_exclusive = m_exclusive_queues.count(queue) > 0;
        const bool is_used = m_queue_users[queue] > 0;
        return is_exclusive || (desc.access == QueueAccess::Exclusive && is_used);
    };
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(), is_held), candidates.end()
    );
    if (candidates.empty())
        throw UnsupportedError(
            "{} has no queue of this kind left that another stream doesn't hold", m_info.name
        );

    constexpr int high_priority = -1;
    constexpr int normal_priority = 0;
    const int priority = desc.priority < 0 ? high_priority : normal_priority;
    const auto has_other_priority = [&](const VulkanSharedQueue* queue) {
        return queue->priority != priority;
    };
    const bool offers_priority =
        !std::all_of(candidates.begin(), candidates.end(), has_other_priority);
    if (offers_priority)
        candidates.erase(
            std::remove_if(candidates.begin(), candidates.end(), has_other_priority),
            candidates.end()
        );

    const auto is_less_used = [&](const VulkanSharedQueue* first, const VulkanSharedQueue* second) {
        return m_queue_users[first] < m_queue_users[second];
    };
    return **std::min_element(candidates.begin(), candidates.end(), is_less_used);
}

}  // namespace chrono_compute
