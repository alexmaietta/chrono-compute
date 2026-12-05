// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/vulkan/device.h"

#include <algorithm>
#include <array>
#include <cstdint>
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
constexpr VkExternalMemoryHandleTypeFlagBits kHostImport =
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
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

class PipelineCacheFile {
  public:
    explicit PipelineCacheFile(const VkPhysicalDeviceProperties& properties)
        : m_disk(util::UserCacheDirectory()), m_key(DescribePipelineCacheKey(properties)),
          m_contents(m_disk.Load(m_key)) {}

    const std::optional<std::string>& Contents() const {
        return m_contents;
    }

    void Write(std::string contents) {
        if (m_contents == contents) {
            return;
        }
        m_disk.Store(m_key, contents);
        m_contents = std::move(contents);
    }

  private:
    util::DiskCache m_disk;
    std::string m_key;
    std::optional<std::string> m_contents;
};

void CreatePipelineCache(Context& context, const std::optional<std::string>& saved) {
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

void SavePipelineCache(const Context& context, PipelineCacheFile& file) {
    std::optional<std::string> data = ReadPipelineCache(context);
    if (!data) {
        util::Log(util::LogLevel::Debug, "the Vulkan driver didn't hand over its pipeline cache");
        return;
    }
    file.Write(std::move(*data));
}

using FamilyIndices = std::array<uint32_t, 2>;

FamilyIndices ListFamilyIndices(const QueueFamilies& families) {
    return {families.compute.index, families.copy.index};
}

VkBufferCreateInfo DescribeBuffer(const QueueFamilies& families, const FamilyIndices& indices,
                                  uint64_t size) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = kBufferUsage;
    if (HasSeparateCopyFamily(families)) {
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = uint32_t(indices.size());
        info.pQueueFamilyIndices = indices.data();
    }
    return info;
}

struct HostRange {
    void* start = nullptr;
    uint64_t bytes = 0;
};

HostRange WidenToImportAlignment(const Context& context, util::Span<std::byte> memory) {
    const uint64_t alignment = context.properties.hostImport.minImportedHostPointerAlignment;
    const auto first = uint64_t(reinterpret_cast<uintptr_t>(memory.data()));
    const uint64_t start = first / alignment * alignment;
    const uint64_t end = std::max(RoundUp(first + memory.size(), alignment), start + alignment);
    return {reinterpret_cast<void*>(uintptr_t(start)), end - start};
}

uint32_t FindCoherentType(const Context& context, uint32_t allowedTypes) {
    constexpr VkMemoryPropertyFlags kCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(context.physical, &memory);
    for (uint32_t type = 0; type < memory.memoryTypeCount; ++type) {
        const bool allowed = (allowedTypes & (1u << type)) != 0;
        if (allowed && (memory.memoryTypes[type].propertyFlags & kCoherent) == kCoherent) {
            return type;
        }
    }
    throw util::UnsupportedError("the Vulkan device can't import this host memory coherently");
}

VkDeviceMemory ImportHostMemory(const Context& context, const HostRange& range, uint32_t type) {
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.pNext = &flags;
    import.handleType = kHostImport;
    import.pHostPointer = range.start;
    VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    info.pNext = &import;
    info.allocationSize = range.bytes;
    info.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    context.Check(context.vk.vkAllocateMemory(context.device, &info, nullptr, &memory),
                  "vkAllocateMemory");
    return memory;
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
        : m_context(FindPhysicalDevice(adapter.uuid), health),
          m_pipelineFile(m_context.properties.base.properties) {
        CreateLogicalDevice(m_context);
        GatherQueues(m_context, m_context.families.compute, m_context.computeQueues);
        if (HasSeparateCopyFamily(m_context.families)) {
            GatherQueues(m_context, m_context.families.copy, m_context.copyQueues);
        }
        CreateAllocator(m_context);
        CreatePipelineLayout(m_context);
        CreatePipelineCache(m_context, m_pipelineFile.Contents());
    }

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory) override {
        return std::make_shared<VulkanAllocation>(m_context, bytes, memory);
    }

    std::shared_ptr<const Allocation> Borrow(util::Span<std::byte> memory,
                                             std::shared_ptr<void> keep) override {
        return std::make_shared<ImportedAllocation>(m_context, memory, std::move(keep));
    }

    std::unique_ptr<BackendQueue> CreateQueue(QueueKind kind) override {
        QueueRing& ring = m_context.Ring(kind);
        const size_t next = ring.next.fetch_add(1, std::memory_order_relaxed);
        return OpenQueue(m_context, *ring.slots[next % ring.slots.size()]);
    }

    std::shared_ptr<const BackendKernel> LoadKernel(const EmbeddedCode& code,
                                                    const EntryPointInfo& entry) override {
        std::shared_ptr<const BackendKernel> kernel = CompileKernel(m_context, code, entry);
        SavePipelineCache(m_context, m_pipelineFile);
        return kernel;
    }

  private:
    Context m_context;
    PipelineCacheFile m_pipelineFile;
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
    if (pipelineCache != VK_NULL_HANDLE) {
        vk.vkDestroyPipelineCache(device, pipelineCache, nullptr);
    }
    if (layout != VK_NULL_HANDLE) {
        vk.vkDestroyPipelineLayout(device, layout, nullptr);
    }
    if (allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator);
    }
    const bool hungDeviceBlocksDestruction = health.IsLost();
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
    const FamilyIndices families = ListFamilyIndices(owner.families);
    const VkBufferCreateInfo info = DescribeBuffer(owner.families, families, size);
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

ImportedAllocation::ImportedAllocation(const Context& owner, std::shared_ptr<void> keep)
    : context(owner), kept(std::move(keep)) {}

ImportedAllocation::ImportedAllocation(const Context& owner, util::Span<std::byte> memory,
                                       std::shared_ptr<void> keep)
    : ImportedAllocation(owner, std::move(keep)) {
    const HostRange range = WidenToImportAlignment(owner, memory);
    VkMemoryHostPointerPropertiesEXT pointer{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    owner.Check(owner.vk.vkGetMemoryHostPointerPropertiesEXT(owner.device, kHostImport, range.start,
                                                             &pointer),
                "vkGetMemoryHostPointerPropertiesEXT");

    const FamilyIndices families = ListFamilyIndices(owner.families);
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = kHostImport;
    VkBufferCreateInfo info = DescribeBuffer(owner.families, families, range.bytes);
    info.pNext = &external;
    owner.Check(owner.vk.vkCreateBuffer(owner.device, &info, nullptr, &buffer), "vkCreateBuffer");

    VkMemoryRequirements requirements{};
    owner.vk.vkGetBufferMemoryRequirements(owner.device, buffer, &requirements);
    memoryBlock = ImportHostMemory(
        owner, range,
        FindCoherentType(owner, pointer.memoryTypeBits & requirements.memoryTypeBits));
    owner.Check(owner.vk.vkBindBufferMemory(owner.device, buffer, memoryBlock, 0),
                "vkBindBufferMemory");

    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = buffer;
    lead = uint64_t(memory.data() - static_cast<std::byte*>(range.start));
    address = owner.vk.vkGetBufferDeviceAddress(owner.device, &addressInfo) + lead;
    bytes = memory.size();
    host = memory;
}

ImportedAllocation::~ImportedAllocation() {
    context.vk.vkDestroyBuffer(context.device, buffer, nullptr);
    context.vk.vkFreeMemory(context.device, memoryBlock, nullptr);
}

Location ImportedAllocation::Root() const {
    return {*this, lead};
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
