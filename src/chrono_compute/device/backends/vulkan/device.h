// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include <volk.h>

#include <vk_mem_alloc.h>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/backends/vulkan/instance.h"
#include "chrono_compute/device/execution/health.h"

namespace chrono_compute::device::backends::vulkan {

struct QueueSlot {
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    std::mutex mutex;
};

struct QueueRing {
    std::vector<std::unique_ptr<QueueSlot>> slots;
    std::atomic<size_t> next{0};
};

struct Context {
    Context(VkPhysicalDevice physicalDevice, Health& deviceHealth);
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context();

    void Check(VkResult result, std::string_view call) const;
    QueueRing& Ring(QueueKind kind);

    Health& health;
    VkPhysicalDevice physical;
    FeatureChain features;
    PropertyChain properties;
    QueueFamilies families;
    VkDevice device = VK_NULL_HANDLE;
    VolkDeviceTable vk{};
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    QueueRing computeQueues;
    QueueRing copyQueues;
};

struct VulkanBuffer : Allocation {
    VkBuffer buffer = VK_NULL_HANDLE;
};

struct VulkanAllocation final : VulkanBuffer {
    VulkanAllocation(const Context& owner, uint64_t size, MemoryType memory);
    VulkanAllocation(const VulkanAllocation&) = delete;
    VulkanAllocation& operator=(const VulkanAllocation&) = delete;
    ~VulkanAllocation() override;

    const Context& context;
    VmaAllocation memoryBlock = VK_NULL_HANDLE;
};

struct ImportedAllocation final : VulkanBuffer {
    ImportedAllocation(const Context& owner, util::Span<std::byte> memory,
                       std::shared_ptr<void> keep);
    ImportedAllocation(const ImportedAllocation&) = delete;
    ImportedAllocation& operator=(const ImportedAllocation&) = delete;
    ~ImportedAllocation() override;

    Location Root() const override;

    const Context& context;
    VkDeviceMemory memoryBlock = VK_NULL_HANDLE;
    uint64_t lead = 0;
    std::shared_ptr<void> kept;

  private:
    ImportedAllocation(const Context& owner, std::shared_ptr<void> keep);
};

struct VulkanKernel final : BackendKernel {
    VulkanKernel(const Context& owner, VkPipeline compiled, uint32_t pushed);
    VulkanKernel(const VulkanKernel&) = delete;
    VulkanKernel& operator=(const VulkanKernel&) = delete;
    ~VulkanKernel() override;

    const Context& context;
    VkPipeline pipeline;
    uint32_t pushBytes;
};

std::shared_ptr<const BackendKernel> CompileKernel(const Context& context, const EmbeddedCode& code,
                                                   const EntryPointInfo& entry);

std::unique_ptr<BackendQueue> OpenQueue(const Context& context, QueueSlot& slot);

} // namespace chrono_compute::device::backends::vulkan
