// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanBuffer.h"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanSharing.h"

namespace chrono_compute {

namespace {

VmaAllocationCreateFlags DescribeHostAccess(MemoryType memory_type)
{
    switch (memory_type)
    {
    case MemoryType::DeviceLocal:
        return 0;
    case MemoryType::Upload:
        return VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
               VMA_ALLOCATION_CREATE_MAPPED_BIT;
    case MemoryType::ReadBack:
        return VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }
    throw ArgumentError("Unknown memory type {}", static_cast<int>(memory_type));
}

}  // namespace

VulkanBuffer::VulkanBuffer(
    std::shared_ptr<const VulkanContext> context,
    const BufferDesc& desc,
    VkBufferUsageFlags usage,
    VulkanSharing sharing
)
    : m_context(std::move(context)),
      m_size(desc.size)
{
    const VkDeviceSize smallest_vulkan_buffer = 1;
    VkBufferCreateInfo buffer = {};
    buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer.size = std::max<VkDeviceSize>(desc.size, smallest_vulkan_buffer);
    buffer.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const std::vector<uint32_t>& families = m_context->GetSharingFamilies();
    const bool is_shared = families.size() > 1;
    buffer.sharingMode = is_shared ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    buffer.queueFamilyIndexCount = is_shared ? static_cast<uint32_t>(families.size()) : 0;
    buffer.pQueueFamilyIndices = is_shared ? families.data() : nullptr;

    VmaAllocationCreateInfo allocation = {};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    allocation.flags = DescribeHostAccess(desc.memory_type);

    VkExternalMemoryBufferCreateInfo external = {};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = shared_memory_type;
    const std::optional<VulkanHandle<VmaPool>>& shared_pool = m_context->GetSharedPool();
    m_is_shareable = shared_pool && sharing == VulkanSharing::Shareable;
    if (m_is_shareable)
    {
        buffer.pNext = &external;
        allocation.pool = shared_pool->Get();
    }

    const VmaAllocator allocator = m_context->GetAllocator();
    VmaAllocationInfo info = {};
    const VkResult result =
        vmaCreateBuffer(allocator, &buffer, &allocation, &m_buffer, &m_allocation, &info);
    Check(result, "Creating a buffer");

    VkBufferDeviceAddressInfo address = {};
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = m_buffer;
    m_address = vkGetBufferDeviceAddress(m_context->GetDevice(), &address);

    if (info.pMappedData)
        m_mapped = static_cast<std::byte*>(info.pMappedData);
}

VulkanBuffer::~VulkanBuffer()
{
    vmaDestroyBuffer(m_context->GetAllocator(), m_buffer, m_allocation);
}

size_t VulkanBuffer::GetSize() const
{
    return m_size;
}

uint64_t VulkanBuffer::GetDeviceAddress() const
{
    return m_address;
}

SharedMemory VulkanBuffer::ShareMemory() const
{
    if (!m_is_shareable)
        throw UnsupportedError(
            "{} cannot share this buffer with other APIs", m_context->GetDeviceName()
        );

    VmaAllocationInfo2 allocation = {};
    vmaGetAllocationInfo2(m_context->GetAllocator(), m_allocation, &allocation);

    const VkDeviceMemory memory = allocation.allocationInfo.deviceMemory;
    const auto share = [&] {
        return std::make_shared<SharedBlock>(
            ExportMemory(m_context->GetDevice(), memory),
            allocation.blockSize,
            allocation.dedicatedMemory == VK_TRUE
        );
    };
    return {
        m_context->GetSharedBlocks().FindOrShare(memory, share), allocation.allocationInfo.offset
    };
}

void VulkanBuffer::Write(size_t offset, const void* data, size_t size)
{
    std::memcpy(GetMappedRange(offset, size), data, size);
    const VkResult result =
        vmaFlushAllocation(m_context->GetAllocator(), m_allocation, offset, size);
    Check(result, "Flushing a buffer write");
}

void VulkanBuffer::Read(size_t offset, void* data, size_t size) const
{
    std::byte* mapped = GetMappedRange(offset, size);
    const VkResult result =
        vmaInvalidateAllocation(m_context->GetAllocator(), m_allocation, offset, size);
    Check(result, "Invalidating a buffer read");
    std::memcpy(data, mapped, size);
}

VkBuffer VulkanBuffer::GetHandle() const
{
    return m_buffer;
}

std::byte* VulkanBuffer::GetMappedRange(size_t offset, size_t size) const
{
    if (!m_mapped)
        throw ArgumentError("Only upload and read-back buffers can be accessed from the host");

    const bool fits_in_buffer = offset <= m_size && size <= m_size - offset;
    if (!fits_in_buffer)
        throw ArgumentError(
            "The range of {} bytes at offset {} is outside a buffer of {} bytes",
            size,
            offset,
            m_size
        );

    return *m_mapped + offset;
}

}  // namespace chrono_compute
