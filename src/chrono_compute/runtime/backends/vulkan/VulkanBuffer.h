// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <optional>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"

namespace chrono_compute {

enum class VulkanSharing { Private, Shareable };

class VulkanBuffer : public IBuffer {
  public:
    VulkanBuffer(
        std::shared_ptr<const VulkanContext> context,
        const BufferDesc& desc,
        VkBufferUsageFlags usage,
        VulkanSharing sharing = VulkanSharing::Private
    );
    ~VulkanBuffer() override;
    VulkanBuffer(const VulkanBuffer&) = delete;
    VulkanBuffer& operator=(const VulkanBuffer&) = delete;

    size_t GetSize() const override;
    uint64_t GetDeviceAddress() const override;
    SharedMemory ShareMemory() const override;
    void Write(size_t offset, const void* data, size_t size) override;
    void Read(size_t offset, void* data, size_t size) const override;

    VkBuffer GetHandle() const;

  private:
    std::byte* GetMappedRange(size_t offset, size_t size) const;

    std::shared_ptr<const VulkanContext> m_context;
    size_t m_size;

    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkDeviceAddress m_address = 0;
    bool m_is_shareable = false;
    std::optional<std::byte*> m_mapped;
};

}  // namespace chrono_compute
