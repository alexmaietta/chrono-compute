// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/vulkan/device.h"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "chrono_compute/device/backends/vulkan/vulkan.h"
#include "chrono_compute/device/memory/alignment.h"
#include "chrono_compute/util/disk_cache.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"

namespace chrono_compute::device::backends::vulkan {
namespace {

constexpr uint32_t kMaxQueuesPerFamily = 4;
constexpr const char* kPortabilitySubset = "VK_KHR_portability_subset";
constexpr VkBufferUsageFlags kBufferUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

QueueFamilies RequireQueueFamilies(VkPhysicalDevice physical) {
    const std::optional<QueueFamilies> families = FindQueueFamilies(physical);
    if (!families) {
        throw util::UnsupportedError("the Vulkan adapter has no compute queue");
    }
    return *families;
}

bool HasSeparateCopyFamily(const QueueFamilies& families) {
    return families.copy.index != families.compute.index;
}

uint32_t CountQueues(const QueueFamily& family) {
    return std::min(family.queues, kMaxQueuesPerFamily);
}

void DisableUnwantedFeatures(FeatureChain& features) {
    features.base.features.robustBufferAccess = VK_FALSE;
    features.v11.protectedMemory = VK_FALSE;
    features.v12.bufferDeviceAddressCaptureReplay = VK_FALSE;
    features.v12.bufferDeviceAddressMultiDevice = VK_FALSE;
    features.v13.robustImageAccess = VK_FALSE;
}

void CreateLogicalDevice(Context& context) {
    const std::vector<float> priorities(kMaxQueuesPerFamily, 1.0f);
    std::vector<VkDeviceQueueCreateInfo> queues;
    std::vector<QueueFamily> families{context.families.compute};
    if (HasSeparateCopyFamily(context.families)) {
        families.push_back(context.families.copy);
    }
    for (const QueueFamily& family : families) {
        VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueFamilyIndex = family.index;
        queue.queueCount = CountQueues(family);
        queue.pQueuePriorities = priorities.data();
        queues.push_back(queue);
    }

    DisableUnwantedFeatures(context.features);
    std::vector<const char*> extensions = context.features.extensions;
    if (HasDeviceExtension(context.physical, kPortabilitySubset)) {
        extensions.push_back(kPortabilitySubset);
    }

    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.pNext = &context.features.base;
    info.queueCreateInfoCount = uint32_t(queues.size());
    info.pQueueCreateInfos = queues.data();
    info.enabledExtensionCount = uint32_t(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    context.Check(vkCreateDevice(context.physical, &info, nullptr, &context.device),
                  "vkCreateDevice");
    volkLoadDeviceTable(&context.vk, context.device);
}

void GatherQueues(Context& context, const QueueFamily& family, QueueRing& ring) {
    for (uint32_t index = 0; index < CountQueues(family); ++index) {
        auto slot = std::make_unique<QueueSlot>();
        slot->family = family.index;
        context.vk.vkGetDeviceQueue(context.device, family.index, index, &slot->queue);
        ring.slots.push_back(std::move(slot));
    }
}

void CreateAllocator(Context& context) {
    VmaAllocatorCreateInfo info{};
    info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    info.physicalDevice = context.physical;
    info.device = context.device;
    info.instance = LoadInstance();
    info.vulkanApiVersion = VK_API_VERSION_1_3;
    VmaVulkanFunctions functions{};
    context.Check(vmaImportVulkanFunctionsFromVolk(&info, &functions),
                  "vmaImportVulkanFunctionsFromVolk");
    info.pVulkanFunctions = &functions;
    context.Check(vmaCreateAllocator(&info, &context.allocator), "vmaCreateAllocator");
}

void CreatePipelineLayout(Context& context) {
    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.size = context.properties.base.properties.limits.maxPushConstantsSize;
    VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;
    context.Check(
        context.vk.vkCreatePipelineLayout(context.device, &info, nullptr, &context.layout),
        "vkCreatePipelineLayout");
}

std::string DescribePipelineCacheKey(const VkPhysicalDeviceProperties& properties) {
    return fmt::format("vulkan pipeline cache {:02x} {:x} {:x} {:x}",
                       fmt::join(properties.pipelineCacheUUID, ""), properties.vendorID,
                       properties.deviceID, properties.driverVersion);
}

void CreatePipelineCache(Context& context) {
    const std::optional<std::string> saved =
        util::DiskCache(util::UserCacheDirectory())
            .Load(DescribePipelineCacheKey(context.properties.base.properties));
    VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (saved) {
        info.initialDataSize = saved->size();
        info.pInitialData = saved->data();
    }
    context.Check(
        context.vk.vkCreatePipelineCache(context.device, &info, nullptr, &context.pipelineCache),
        "vkCreatePipelineCache");
}

std::optional<std::string> ReadPipelineCache(const Context& context) {
    size_t bytes = 0;
    if (context.vk.vkGetPipelineCacheData(context.device, context.pipelineCache, &bytes, nullptr) !=
        VK_SUCCESS) {
        return std::nullopt;
    }
    std::string data(bytes, '\0');
    if (context.vk.vkGetPipelineCacheData(context.device, context.pipelineCache, &bytes,
                                          data.data()) != VK_SUCCESS) {
        return std::nullopt;
    }
    data.resize(bytes);
    return data;
}

void SavePipelineCache(const Context& context) {
    const std::optional<std::string> data = ReadPipelineCache(context);
    if (!data) {
        util::Log(util::LogLevel::Debug, "the Vulkan driver didn't hand over its pipeline cache");
        return;
    }

    const util::DiskCache disk(util::UserCacheDirectory());
    const std::string key = DescribePipelineCacheKey(context.properties.base.properties);
    if (disk.Load(key) != data) {
        disk.Store(key, *data);
    }
}

VmaAllocationCreateInfo DescribeMemory(MemoryType memory) {
    VmaAllocationCreateInfo info{};
    switch (memory) {
        case MemoryType::Device:
            info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            break;
        case MemoryType::Upload:
            info.usage = VMA_MEMORY_USAGE_AUTO;
            info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                         VMA_ALLOCATION_CREATE_MAPPED_BIT;
            info.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
        case MemoryType::Readback:
            info.usage = VMA_MEMORY_USAGE_AUTO;
            info.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            info.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
        case MemoryType::Shared:
            info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            info.flags =
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            info.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            break;
    }
    return info;
}

class VulkanDevice final : public BackendDevice {
  public:
    VulkanDevice(const AdapterInfo& adapter, Health& health)
        : m_context(FindPhysicalDevice(adapter.uuid), health) {
        CreateLogicalDevice(m_context);
        GatherQueues(m_context, m_context.families.compute, m_context.computeQueues);
        if (HasSeparateCopyFamily(m_context.families)) {
            GatherQueues(m_context, m_context.families.copy, m_context.copyQueues);
        }
        CreateAllocator(m_context);
        CreatePipelineLayout(m_context);
        CreatePipelineCache(m_context);
    }

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory) override {
        return std::make_shared<VulkanAllocation>(m_context, bytes, memory);
    }

    std::shared_ptr<const Allocation> Borrow(util::Span<std::byte>,
                                             std::shared_ptr<void>) override {
        throw util::UnsupportedError("a Vulkan device can't borrow host memory yet");
    }

    std::unique_ptr<BackendQueue> CreateQueue(QueueKind kind) override {
        QueueRing& ring = m_context.Ring(kind);
        const size_t next = ring.next.fetch_add(1, std::memory_order_relaxed);
        return OpenQueue(m_context, *ring.slots[next % ring.slots.size()]);
    }

    std::shared_ptr<const BackendKernel> LoadKernel(const EmbeddedCode& code,
                                                    const EntryPointInfo& entry) override {
        return CompileKernel(m_context, code, entry);
    }

  private:
    Context m_context;
};

class VulkanProvider final : public BackendProvider {
  public:
    Backend Kind() const override {
        return Backend::Vulkan;
    }

    KernelTarget Target() const override {
        return KernelTarget::Spirv;
    }

    std::vector<AdapterInfo> ListAdapters() const override {
        return vulkan::ListAdapters();
    }

    std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo& adapter,
                                                Health& health) const override {
        return std::make_unique<VulkanDevice>(adapter, health);
    }
};

} // namespace

Context::Context(VkPhysicalDevice physicalDevice, Health& deviceHealth)
    : health(deviceHealth), physical(physicalDevice), features(physicalDevice),
      properties(physicalDevice), families(RequireQueueFamilies(physicalDevice)) {}

Context::~Context() {
    const bool hungDeviceBlocksDestruction = health.IsLost();
    if (pipelineCache != VK_NULL_HANDLE) {
        if (!hungDeviceBlocksDestruction) {
            util::RunLoggingExceptions("saving the Vulkan pipeline cache",
                                       [this] { SavePipelineCache(*this); });
        }
        vk.vkDestroyPipelineCache(device, pipelineCache, nullptr);
    }
    if (layout != VK_NULL_HANDLE) {
        vk.vkDestroyPipelineLayout(device, layout, nullptr);
    }
    if (allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator);
    }
    if (device != VK_NULL_HANDLE && !hungDeviceBlocksDestruction) {
        vk.vkDestroyDevice(device, nullptr);
    }
}

void Context::Check(VkResult result, std::string_view call) const {
    if (result == VK_ERROR_DEVICE_LOST) {
        health.Lose(DescribeFailure(result, call));
        health.ThrowIfLost();
    }
    vulkan::Check(result, call);
}

QueueRing& Context::Ring(QueueKind kind) {
    const bool copiesApart = kind == QueueKind::Copy && HasSeparateCopyFamily(families);
    return copiesApart ? copyQueues : computeQueues;
}

VulkanAllocation::VulkanAllocation(const Context& owner, uint64_t size, MemoryType memory)
    : context(owner) {
    const uint32_t familyIndices[] = {owner.families.compute.index, owner.families.copy.index};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = kBufferUsage;
    if (HasSeparateCopyFamily(owner.families)) {
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices = familyIndices;
    }
    const VmaAllocationCreateInfo placement = DescribeMemory(memory);
    VmaAllocationInfo placed{};
    owner.Check(vmaCreateBufferWithAlignment(owner.allocator, &info, &placement,
                                             kAllocationAlignment, &buffer, &memoryBlock, &placed),
                "vmaCreateBufferWithAlignment");

    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = buffer;
    address = owner.vk.vkGetBufferDeviceAddress(owner.device, &addressInfo);
    bytes = size;
    if (placed.pMappedData) {
        host = {static_cast<std::byte*>(placed.pMappedData), size_t(size)};
    }
}

VulkanAllocation::~VulkanAllocation() {
    vmaDestroyBuffer(context.allocator, buffer, memoryBlock);
}

VulkanKernel::VulkanKernel(const Context& owner, VkPipeline compiled, uint32_t pushed)
    : context(owner), pipeline(compiled), pushBytes(pushed) {}

VulkanKernel::~VulkanKernel() {
    context.vk.vkDestroyPipeline(context.device, pipeline, nullptr);
}

const BackendProvider& GetProvider() {
    static const VulkanProvider kProvider;
    return kProvider;
}

} // namespace chrono_compute::device::backends::vulkan
