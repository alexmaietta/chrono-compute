// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"

#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanSharing.h"

namespace chrono_compute {

namespace {

template <typename Function>
Function LoadFunction(VkDevice device, const char* name)
{
    const PFN_vkVoidFunction function = vkGetDeviceProcAddr(device, name);
    if (!function)
        throw DriverError("The Vulkan driver has no {}", name);
    return reinterpret_cast<Function>(function);
}

VulkanRayTracingFunctions LoadRayTracingFunctions(VkDevice device)
{
    VulkanRayTracingFunctions functions;
    functions.create_acceleration_structure = LoadFunction<PFN_vkCreateAccelerationStructureKHR>(
        device, "vkCreateAccelerationStructureKHR"
    );
    functions.destroy_acceleration_structure = LoadFunction<PFN_vkDestroyAccelerationStructureKHR>(
        device, "vkDestroyAccelerationStructureKHR"
    );
    functions.get_build_sizes = LoadFunction<PFN_vkGetAccelerationStructureBuildSizesKHR>(
        device, "vkGetAccelerationStructureBuildSizesKHR"
    );
    functions.get_acceleration_structure_address =
        LoadFunction<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
            device, "vkGetAccelerationStructureDeviceAddressKHR"
        );
    functions.cmd_build_acceleration_structures =
        LoadFunction<PFN_vkCmdBuildAccelerationStructuresKHR>(
            device, "vkCmdBuildAccelerationStructuresKHR"
        );
    functions.cmd_write_acceleration_structure_properties =
        LoadFunction<PFN_vkCmdWriteAccelerationStructuresPropertiesKHR>(
            device, "vkCmdWriteAccelerationStructuresPropertiesKHR"
        );
    functions.cmd_copy_acceleration_structure = LoadFunction<PFN_vkCmdCopyAccelerationStructureKHR>(
        device, "vkCmdCopyAccelerationStructureKHR"
    );
    return functions;
}

VulkanConditionalFunctions LoadConditionalFunctions(VkDevice device)
{
    VulkanConditionalFunctions functions;
    functions.cmd_begin_conditional_rendering = LoadFunction<PFN_vkCmdBeginConditionalRenderingEXT>(
        device, "vkCmdBeginConditionalRenderingEXT"
    );
    functions.cmd_end_conditional_rendering = LoadFunction<PFN_vkCmdEndConditionalRenderingEXT>(
        device, "vkCmdEndConditionalRenderingEXT"
    );
    return functions;
}

VkDeviceSize ReadScratchAlignment(VkPhysicalDevice physical_device)
{
    VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration_structures = {};
    acceleration_structures.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;

    VkPhysicalDeviceProperties2 properties = {};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &acceleration_structures;
    vkGetPhysicalDeviceProperties2(physical_device, &properties);

    return acceleration_structures.minAccelerationStructureScratchOffsetAlignment;
}

std::optional<VulkanRayTracingSupport> LoadRayTracingSupport(
    VkPhysicalDevice physical_device,
    VkDevice device
)
{
    if (!SupportsRayTracing(physical_device))
        return std::nullopt;
    return VulkanRayTracingSupport{
        LoadRayTracingFunctions(device), ReadScratchAlignment(physical_device)
    };
}

void VKAPI_PTR
ForgetSharedBlock(VmaAllocator, uint32_t, VkDeviceMemory memory, VkDeviceSize, void* blocks)
{
    static_cast<VulkanSharedBlocks*>(blocks)->Forget(memory);
}

VulkanHandle<VmaAllocator> CreateAllocator(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    VulkanSharedBlocks& shared_blocks
)
{
    VmaDeviceMemoryCallbacks callbacks = {};
    callbacks.pfnFree = ForgetSharedBlock;
    callbacks.pUserData = &shared_blocks;

    VmaVulkanFunctions functions = {};
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo info = {};
    info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    info.instance = instance;
    info.physicalDevice = physical_device;
    info.device = device;
    info.vulkanApiVersion = VK_API_VERSION_1_3;
    info.pDeviceMemoryCallbacks = &callbacks;
    info.pVulkanFunctions = &functions;

    VmaAllocator allocator = VK_NULL_HANDLE;
    Check(vmaCreateAllocator(&info, &allocator), "Creating the memory allocator");
    return {allocator, vmaDestroyAllocator};
}

VkBufferUsageFlags DescribeBufferUsage(bool has_ray_tracing)
{
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!has_ray_tracing)
        return usage;
    return usage | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
}

std::optional<VulkanHandle<VmaPool>> CreateSharedPool(
    VkPhysicalDevice physical_device,
    VmaAllocator allocator,
    VkBufferUsageFlags usage
)
{
    if (!SupportsSharing(physical_device))
        return std::nullopt;

    static const VkExportMemoryAllocateInfo exported = {
        VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, nullptr, shared_memory_type
    };

    VkExternalMemoryBufferCreateInfo external = {};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = exported.handleTypes;
    VkBufferCreateInfo buffer = {};
    buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer.pNext = &external;
    buffer.size = 1;
    buffer.usage = usage;
    VmaAllocationCreateInfo allocation = {};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;

    VmaPoolCreateInfo info = {};
    info.pMemoryAllocateNext = const_cast<VkExportMemoryAllocateInfo*>(&exported);
    Check(
        vmaFindMemoryTypeIndexForBufferInfo(allocator, &buffer, &allocation, &info.memoryTypeIndex),
        "Finding memory to share"
    );

    VmaPool pool = VK_NULL_HANDLE;
    Check(vmaCreatePool(allocator, &info, &pool), "Creating the shared memory pool");
    return VulkanHandle<VmaPool>(pool, [allocator](VmaPool owned) {
        vmaDestroyPool(allocator, owned);
    });
}

std::vector<uint32_t> ListSharingFamilies(const std::vector<VulkanQueueRequest>& requests)
{
    std::vector<uint32_t> families;
    for (const VulkanQueueRequest& request : requests)
        families.push_back(request.family);
    return families;
}

std::vector<std::unique_ptr<VulkanSharedQueue>> GetQueues(
    VkDevice device,
    const std::vector<VulkanQueueRequest>& requests
)
{
    std::vector<std::unique_ptr<VulkanSharedQueue>> queues;
    for (const VulkanQueueRequest& request : requests)
    {
        for (uint32_t index = 0; index < request.count; ++index)
        {
            auto queue = std::make_unique<VulkanSharedQueue>();
            vkGetDeviceQueue(device, request.family, index, &queue->handle);
            queue->family = request.family;
            queue->index = index;
            queue->priority = ChooseQueuePriority(index, request.count);
            queues.push_back(std::move(queue));
        }
    }
    return queues;
}

}  // namespace

void VulkanSharedBlocks::Forget(VkDeviceMemory memory)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_blocks.erase(memory);
}

VulkanContext::VulkanContext(
    std::shared_ptr<const VulkanInstance> instance,
    const VulkanDeviceSetup& setup
)
    : m_instance(std::move(instance)),
      m_physical_device(setup.physical_device),
      m_queue_families(setup.queue_families),
      m_queue_requests(ListQueueRequests(m_physical_device, m_queue_families)),
      m_sharing_families(ListSharingFamilies(m_queue_requests)),
      m_properties(ReadProperties(m_physical_device)),
      m_has_presentation(SupportsPresentation(m_physical_device) && m_queue_families.graphics),
      m_has_graphics(SupportsGraphics(m_physical_device) && m_queue_families.graphics),
      m_reports_driver_memory(SupportsMemoryReports(m_physical_device)),
      m_driver_memory(m_physical_device),
      m_device(CreateLogicalDevice(
          m_physical_device,
          m_queue_requests,
          setup.create_device,
          m_driver_memory
      )),
      m_queues(GetQueues(m_device.Get(), m_queue_requests)),
      m_ray_tracing(LoadRayTracingSupport(m_physical_device, m_device.Get())),
      m_conditional(LoadConditionalFunctions(m_device.Get())),
      m_allocator(CreateAllocator(
          m_instance->GetHandle(),
          m_physical_device,
          m_device.Get(),
          m_shared_blocks
      )),
      m_shared_pool(CreateSharedPool(m_physical_device, m_allocator.Get(), GetBufferUsage())),
      m_descriptor_table(m_device.Get())
{
}

VulkanContext::~VulkanContext()
{
    vkDeviceWaitIdle(m_device.Get());
}

const VulkanInstance& VulkanContext::GetInstance() const
{
    return *m_instance;
}

VkPhysicalDevice VulkanContext::GetPhysicalDevice() const
{
    return m_physical_device;
}

VkDevice VulkanContext::GetDevice() const
{
    return m_device.Get();
}

uint32_t VulkanContext::GetQueueFamily(QueueKind kind) const
{
    switch (kind)
    {
    case QueueKind::Compute:
        return m_queue_families.compute;
    case QueueKind::Copy:
        return m_queue_families.copy;
    case QueueKind::Graphics:
        if (!m_queue_families.graphics)
            throw UnsupportedError("{} has no graphics queue", GetDeviceName());
        return *m_queue_families.graphics;
    }
    throw ArgumentError("Unknown queue kind {}", static_cast<int>(kind));
}

std::vector<VulkanSharedQueue*> VulkanContext::ListQueues(uint32_t family) const
{
    std::vector<VulkanSharedQueue*> queues;
    for (const std::unique_ptr<VulkanSharedQueue>& queue : m_queues)
    {
        if (queue->family == family)
            queues.push_back(queue.get());
    }
    return queues;
}

const std::vector<uint32_t>& VulkanContext::GetSharingFamilies() const
{
    return m_sharing_families;
}

const VkPhysicalDeviceProperties& VulkanContext::GetProperties() const
{
    return m_properties;
}

std::string VulkanContext::GetDeviceName() const
{
    return m_properties.deviceName;
}

double VulkanContext::GetTimestampPeriod() const
{
    const VkQueueFamilyProperties family =
        ListQueueFamilies(m_physical_device).at(m_queue_families.compute);
    if (family.timestampValidBits == 0)
        throw UnsupportedError("{} cannot time work on its compute queue", GetDeviceName());
    return m_properties.limits.timestampPeriod;
}

uint32_t VulkanContext::GetMaxPushConstantsSize() const
{
    return m_properties.limits.maxPushConstantsSize;
}

VkDeviceSize VulkanContext::GetScratchAlignment() const
{
    return RequireRayTracing().scratch_alignment;
}

const VulkanRayTracingFunctions& VulkanContext::GetRayTracingFunctions() const
{
    return RequireRayTracing().functions;
}

const VulkanConditionalFunctions& VulkanContext::GetConditionalFunctions() const
{
    return m_conditional;
}

const std::optional<VulkanDebugFunctions>& VulkanContext::GetDebugFunctions() const
{
    return m_instance->GetDebugFunctions();
}

VmaAllocator VulkanContext::GetAllocator() const
{
    return m_allocator.Get();
}

const std::optional<VulkanHandle<VmaPool>>& VulkanContext::GetSharedPool() const
{
    return m_shared_pool;
}

VulkanSharedBlocks& VulkanContext::GetSharedBlocks() const
{
    return m_shared_blocks;
}

VkBufferUsageFlags VulkanContext::GetBufferUsage() const
{
    return DescribeBufferUsage(HasRayTracing());
}

VulkanDescriptorTable& VulkanContext::GetDescriptorTable() const
{
    return m_descriptor_table;
}

bool VulkanContext::HasPresentation() const
{
    return m_has_presentation;
}

bool VulkanContext::ReportsDriverMemory() const
{
    return m_reports_driver_memory;
}

const VulkanDriverMemory& VulkanContext::GetDriverMemory() const
{
    return m_driver_memory;
}

bool VulkanContext::HasGraphics() const
{
    return m_has_graphics;
}

bool VulkanContext::HasRayTracing() const
{
    return m_ray_tracing.has_value();
}

const VulkanRayTracingSupport& VulkanContext::RequireRayTracing() const
{
    if (!m_ray_tracing)
        throw UnsupportedError("{} has no ray tracing", GetDeviceName());
    return *m_ray_tracing;
}

}  // namespace chrono_compute
