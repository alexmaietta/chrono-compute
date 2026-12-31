// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanTimestamp.h"

#include <cmath>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

VulkanHandle<VkQueryPool> CreateQueryPool(VkDevice device)
{
    VkQueryPoolCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = 1;

    VkQueryPool pool = VK_NULL_HANDLE;
    Check(vkCreateQueryPool(device, &info, nullptr, &pool), "Creating a timestamp query");
    return {device, pool, vkDestroyQueryPool};
}

}  // namespace

VulkanTimestamp::VulkanTimestamp(std::shared_ptr<const VulkanContext> context)
    : m_context(std::move(context)),
      m_period(m_context->GetTimestampPeriod()),
      m_pool(CreateQueryPool(m_context->GetDevice()))
{
}

uint64_t VulkanTimestamp::ReadNanoseconds() const
{
    if (!m_is_submitted)
        throw ArgumentError("Reading a timestamp needs submitted work that writes it");

    uint64_t ticks = 0;
    const VkDevice device = m_context->GetDevice();
    const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;
    const VkResult result = vkGetQueryPoolResults(
        device, m_pool.Get(), 0, 1, sizeof(ticks), &ticks, sizeof(ticks), flags
    );
    Check(result, "Reading a timestamp");

    return static_cast<uint64_t>(std::llround(static_cast<double>(ticks) * m_period));
}

VkQueryPool VulkanTimestamp::GetPool() const
{
    return m_pool.Get();
}

void VulkanTimestamp::MarkSubmitted()
{
    m_is_submitted = true;
}

}  // namespace chrono_compute
