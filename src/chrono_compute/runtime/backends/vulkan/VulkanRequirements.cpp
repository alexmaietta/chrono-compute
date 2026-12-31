// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanRequirements.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanSharing.h"

namespace chrono_compute {

namespace {

using ExtensionSet = std::set<std::string>;

struct FeatureChain {
    VkPhysicalDeviceFeatures2 features = {};
    VkPhysicalDeviceVulkan11Features vulkan11 = {};
    VkPhysicalDeviceVulkan12Features vulkan12 = {};
    VkPhysicalDeviceVulkan13Features vulkan13 = {};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_structure = {};
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float = {};
    VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional_rendering = {};
    VkPhysicalDeviceDeviceMemoryReportFeaturesEXT memory_report = {};

    explicit FeatureChain(const ExtensionSet& extensions)
    {
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        vulkan11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        acceleration_structure.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        ray_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        atomic_float.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        conditional_rendering.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        memory_report.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT;

        void** tail = &features.pNext;
        auto link = [&](auto& structure) {
            *tail = &structure;
            tail = &structure.pNext;
        };
        auto link_with = [&](const char* extension, auto& structure) {
            if (extensions.count(extension) > 0)
                link(structure);
        };

        link(vulkan11);
        link(vulkan12);
        link(vulkan13);
        link_with(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, acceleration_structure);
        link_with(VK_KHR_RAY_QUERY_EXTENSION_NAME, ray_query);
        link_with(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, atomic_float);
        link_with(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME, conditional_rendering);
        link_with(VK_EXT_DEVICE_MEMORY_REPORT_EXTENSION_NAME, memory_report);
    }
    FeatureChain(const FeatureChain&) = delete;
    FeatureChain& operator=(const FeatureChain&) = delete;
};

using FeatureFlag = VkBool32& (*)(FeatureChain&);

template <auto flag>
VkBool32& SelectCoreFeature(FeatureChain& chain)
{
    return chain.features.features.*flag;
}

template <auto structure, auto flag>
VkBool32& SelectFeature(FeatureChain& chain)
{
    return (chain.*structure).*flag;
}

struct Capability {
    std::vector<const char*> extensions;
    std::vector<FeatureFlag> features;
};

const Capability compute = {
    {},
    {
        SelectCoreFeature<&VkPhysicalDeviceFeatures::shaderInt16>,
        SelectCoreFeature<&VkPhysicalDeviceFeatures::shaderInt64>,
        SelectCoreFeature<&VkPhysicalDeviceFeatures::shaderFloat64>,
        SelectFeature<&FeatureChain::vulkan12, &VkPhysicalDeviceVulkan12Features::shaderInt8>,
        SelectFeature<&FeatureChain::vulkan12, &VkPhysicalDeviceVulkan12Features::shaderFloat16>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::storageBuffer8BitAccess>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::storagePushConstant8>,
        SelectFeature<
            &FeatureChain::vulkan11,
            &VkPhysicalDeviceVulkan11Features::storageBuffer16BitAccess>,
        SelectFeature<
            &FeatureChain::vulkan11,
            &VkPhysicalDeviceVulkan11Features::storagePushConstant16>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::bufferDeviceAddress>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::scalarBlockLayout>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::timelineSemaphore>,
        SelectFeature<
            &FeatureChain::vulkan13,
            &VkPhysicalDeviceVulkan13Features::shaderIntegerDotProduct>,
    },
};

const Capability atomics = {
    {
        VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
    },
    {
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::shaderBufferInt64Atomics>,
        SelectFeature<
            &FeatureChain::atomic_float,
            &VkPhysicalDeviceShaderAtomicFloatFeaturesEXT::shaderBufferFloat32AtomicAdd>,
    },
};

const Capability ray_query = {
    {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    },
    {
        SelectFeature<
            &FeatureChain::acceleration_structure,
            &VkPhysicalDeviceAccelerationStructureFeaturesKHR::accelerationStructure>,
        SelectFeature<&FeatureChain::ray_query, &VkPhysicalDeviceRayQueryFeaturesKHR::rayQuery>,
    },
};

const Capability conditional_dispatch = {
    {
        VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME,
    },
    {
        SelectFeature<
            &FeatureChain::conditional_rendering,
            &VkPhysicalDeviceConditionalRenderingFeaturesEXT::conditionalRendering>,
    },
};

const Capability descriptor_table = {
    {},
    {
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::runtimeDescriptorArray>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::descriptorBindingPartiallyBound>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::descriptorBindingUpdateUnusedWhilePending>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::descriptorBindingSampledImageUpdateAfterBind>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::shaderSampledImageArrayNonUniformIndexing>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::descriptorBindingStorageImageUpdateAfterBind>,
        SelectFeature<
            &FeatureChain::vulkan12,
            &VkPhysicalDeviceVulkan12Features::shaderStorageImageArrayNonUniformIndexing>,
        SelectCoreFeature<&VkPhysicalDeviceFeatures::shaderStorageImageWriteWithoutFormat>,
        SelectCoreFeature<&VkPhysicalDeviceFeatures::shaderStorageImageExtendedFormats>,
    },
};

const Capability block_compression = {
    {},
    {
        SelectCoreFeature<&VkPhysicalDeviceFeatures::textureCompressionBC>,
    },
};

const Capability graphics = {
    {},
    {
        SelectCoreFeature<&VkPhysicalDeviceFeatures::vertexPipelineStoresAndAtomics>,
        SelectCoreFeature<&VkPhysicalDeviceFeatures::fragmentStoresAndAtomics>,
        SelectFeature<
            &FeatureChain::vulkan11,
            &VkPhysicalDeviceVulkan11Features::shaderDrawParameters>,
        SelectFeature<&FeatureChain::vulkan13, &VkPhysicalDeviceVulkan13Features::dynamicRendering>,
    },
};

const Capability presentation = {
    {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    },
    {},
};

const Capability sharing = {ListSharingExtensions(), {}};

const Capability memory_reports = {
    {
        VK_EXT_DEVICE_MEMORY_REPORT_EXTENSION_NAME,
    },
    {
        SelectFeature<
            &FeatureChain::memory_report,
            &VkPhysicalDeviceDeviceMemoryReportFeaturesEXT::deviceMemoryReport>,
    },
};

const std::array<const Capability*, 4> required_capabilities =
    {&compute, &atomics, &conditional_dispatch, &descriptor_table};

ExtensionSet ListExtensions(VkPhysicalDevice device)
{
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> properties(count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, properties.data());

    ExtensionSet extensions;
    for (const VkExtensionProperties& extension : properties)
        extensions.insert(extension.extensionName);
    return extensions;
}

bool Supports(VkPhysicalDevice device, const Capability& capability)
{
    const ExtensionSet offered = ListExtensions(device);
    FeatureChain supported(offered);
    vkGetPhysicalDeviceFeatures2(device, &supported.features);

    const bool offers_extensions = std::all_of(
        capability.extensions.begin(), capability.extensions.end(), [&](const char* extension) {
            return offered.count(extension) > 0;
        }
    );
    const bool offers_features =
        std::all_of(capability.features.begin(), capability.features.end(), [&](FeatureFlag flag) {
            return flag(supported) == VK_TRUE;
        });
    return offers_extensions && offers_features;
}

VkDriverId ReadDriverId(VkPhysicalDevice device)
{
    VkPhysicalDeviceDriverProperties driver = {};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 properties = {};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &driver;
    vkGetPhysicalDeviceProperties2(device, &properties);
    return driver.driverID;
}

bool SharesMemory(VkPhysicalDevice device)
{
    VkPhysicalDeviceExternalBufferInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    info.handleType = shared_memory_type;
    VkExternalBufferProperties properties = {};
    properties.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    vkGetPhysicalDeviceExternalBufferProperties(device, &info, &properties);

    const VkExternalMemoryFeatureFlags features =
        properties.externalMemoryProperties.externalMemoryFeatures;
    return (features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0;
}

bool SharesTimelines(VkPhysicalDevice device)
{
    VkSemaphoreTypeCreateInfo type = {};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkPhysicalDeviceExternalSemaphoreInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
    info.pNext = &type;
    info.handleType = shared_semaphore_type;
    VkExternalSemaphoreProperties properties = {};
    properties.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
    vkGetPhysicalDeviceExternalSemaphoreProperties(device, &info, &properties);

    const VkExternalSemaphoreFeatureFlags features = properties.externalSemaphoreFeatures;
    return (features & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0;
}

std::vector<const Capability*> ListEnabledCapabilities(VkPhysicalDevice device)
{
    std::vector<const Capability*> capabilities(
        required_capabilities.begin(), required_capabilities.end()
    );
    if (SupportsRayTracing(device))
        capabilities.push_back(&ray_query);
    if (Supports(device, block_compression))
        capabilities.push_back(&block_compression);
    if (SupportsGraphics(device))
        capabilities.push_back(&graphics);
    if (Supports(device, presentation))
        capabilities.push_back(&presentation);
    if (SupportsSharing(device))
        capabilities.push_back(&sharing);
    if (SupportsMemoryReports(device))
        capabilities.push_back(&memory_reports);
    return capabilities;
}

std::vector<const char*> ListCapabilityExtensions(
    const std::vector<const Capability*>& capabilities
)
{
    std::vector<const char*> extensions;
    for (const Capability* capability : capabilities)
        extensions.insert(
            extensions.end(), capability->extensions.begin(), capability->extensions.end()
        );
    return extensions;
}

}  // namespace

bool MeetsRequirements(VkPhysicalDevice device)
{
    if (ReadProperties(device).apiVersion < VK_API_VERSION_1_3)
        return false;

    return std::all_of(
        required_capabilities.begin(),
        required_capabilities.end(),
        [&](const Capability* capability) { return Supports(device, *capability); }
    );
}

bool DropsVisibleInstances(VkDriverId driver, uint32_t version)
{
    constexpr uint32_t first_broken = VK_MAKE_API_VERSION(0, 25, 1, 0);
    constexpr uint32_t first_fixed_in_26_2 = VK_MAKE_API_VERSION(0, 26, 2, 8);
    constexpr uint32_t first_in_26_3 = VK_MAKE_API_VERSION(0, 26, 3, 0);
    constexpr uint32_t first_fixed_in_26_3 = VK_MAKE_API_VERSION(0, 26, 3, 2);

    if (driver != VK_DRIVER_ID_MESA_LLVMPIPE)
        return false;

    const bool is_broken_before_26_3 = version >= first_broken && version < first_fixed_in_26_2;
    const bool is_broken_in_26_3 = version >= first_in_26_3 && version < first_fixed_in_26_3;
    return is_broken_before_26_3 || is_broken_in_26_3;
}

bool SupportsRayTracing(VkPhysicalDevice device)
{
    return Supports(device, ray_query) &&
           !DropsVisibleInstances(ReadDriverId(device), ReadProperties(device).driverVersion);
}

bool SupportsBlockCompression(VkPhysicalDevice device)
{
    return Supports(device, block_compression);
}

bool SupportsGraphics(VkPhysicalDevice device)
{
    return Supports(device, graphics);
}

bool SupportsPresentation(VkPhysicalDevice device)
{
    return Supports(device, presentation);
}

bool SupportsSharing(VkPhysicalDevice device)
{
    return SharesMemory(device) && SharesTimelines(device) && Supports(device, sharing);
}

std::optional<PciAddress> ReadPciAddress(VkPhysicalDevice device)
{
    if (ListExtensions(device).count(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0)
        return std::nullopt;

    VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {};
    pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 properties = {};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &pci;
    vkGetPhysicalDeviceProperties2(device, &properties);
    return PciAddress{pci.pciDomain, pci.pciBus, pci.pciDevice};
}

VkPhysicalDeviceProperties ReadProperties(VkPhysicalDevice device)
{
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(device, &properties);
    return properties;
}

bool SupportsMemoryReports(VkPhysicalDevice device)
{
    return Supports(device, memory_reports);
}

size_t MeasureFreeMemory(VkPhysicalDevice device)
{
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory = {};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    const bool knows_budget = ListExtensions(device).count(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) > 0;
    if (knows_budget)
        memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(device, &memory);

    size_t free = 0;
    for (uint32_t index = 0; index < memory.memoryProperties.memoryHeapCount; ++index)
    {
        const VkMemoryHeap& heap = memory.memoryProperties.memoryHeaps[index];
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        const VkDeviceSize used = std::min(budget.heapUsage[index], budget.heapBudget[index]);
        free += knows_budget ? budget.heapBudget[index] - used : heap.size;
    }
    return free;
}

DeviceInfo DescribeDevice(VkPhysicalDevice device)
{
    const VkPhysicalDeviceProperties properties = ReadProperties(device);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(device, &memory);

    size_t total_memory = 0;
    for (uint32_t index = 0; index < memory.memoryHeapCount; ++index)
    {
        const VkMemoryHeap& heap = memory.memoryHeaps[index];
        if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            total_memory += heap.size;
    }

    DeviceInfo info = {};
    info.name = properties.deviceName;
    info.is_cpu = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    info.supports_ray_tracing = SupportsRayTracing(device);
    info.has_texture_hardware = true;
    info.has_64_bit_compare_exchange = true;
    info.shares_memory = SupportsSharing(device);
    info.total_memory = total_memory;
    info.pci_address = ReadPciAddress(device);
    info.backend_kind = BackendKind::Vulkan;
    std::copy_n(
        std::begin(properties.limits.maxComputeWorkGroupCount),
        info.largest_group_count.size(),
        info.largest_group_count.begin()
    );
    return info;
}

std::vector<VkQueueFamilyProperties> ListQueueFamilies(VkPhysicalDevice device)
{
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    return families;
}

std::optional<VulkanQueueFamilies> ChooseQueueFamilies(VkPhysicalDevice device)
{
    const std::vector<VkQueueFamilyProperties> families = ListQueueFamilies(device);
    const VkQueueFlags copy_flags =
        VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_PROTECTED_BIT;
    const VkQueueFlags graphics_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;

    std::optional<uint32_t> compute_family;
    std::optional<uint32_t> copy_family;
    std::optional<uint32_t> graphics_family;
    for (uint32_t index = 0; index < families.size(); ++index)
    {
        const VkQueueFamilyProperties& family = families[index];
        const bool runs_kernels = (family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        const bool only_copies = (family.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
                                 (family.queueFlags & ~copy_flags) == 0;
        const bool runs_graphics = (family.queueFlags & graphics_flags) == graphics_flags;

        if (runs_kernels &&
            (!compute_family || family.queueCount > families[*compute_family].queueCount))
            compute_family = index;
        if (only_copies && (!copy_family || family.queueCount > families[*copy_family].queueCount))
            copy_family = index;
        if (runs_graphics && !graphics_family)
            graphics_family = index;
    }

    if (!compute_family)
        return std::nullopt;
    return VulkanQueueFamilies{
        *compute_family, copy_family.value_or(*compute_family), graphics_family
    };
}

std::vector<VulkanQueueRequest> ListQueueRequests(
    VkPhysicalDevice device,
    const VulkanQueueFamilies& families
)
{
    const std::vector<VkQueueFamilyProperties> properties = ListQueueFamilies(device);
    std::vector<VulkanQueueRequest> requests = {
        {families.compute, properties[families.compute].queueCount}
    };
    if (families.copy != families.compute)
        requests.push_back({families.copy, properties[families.copy].queueCount});

    const bool needs_graphics_queue = families.graphics && *families.graphics != families.compute;
    if (needs_graphics_queue)
        requests.push_back({*families.graphics, 1});
    return requests;
}

int ChooseQueuePriority(uint32_t index, uint32_t count)
{
    constexpr int high_priority = -1;
    constexpr int normal_priority = 0;
    return index < count / 2 ? high_priority : normal_priority;
}

VkDevice CreateDeviceHandle(VkPhysicalDevice device, const VkDeviceCreateInfo& info)
{
    VkDevice logical_device = VK_NULL_HANDLE;
    Check(vkCreateDevice(device, &info, nullptr, &logical_device), "Creating the Vulkan device");
    return logical_device;
}

VulkanHandle<VkDevice> CreateLogicalDevice(
    VkPhysicalDevice device,
    const std::vector<VulkanQueueRequest>& requests,
    const VulkanDeviceCreator& create_device,
    VulkanDriverMemory& driver_memory
)
{
    constexpr float high_priority = 1.0f;
    constexpr float normal_priority = 0.5f;
    std::vector<std::vector<float>> priorities;
    std::vector<VkDeviceQueueCreateInfo> queues;
    for (const VulkanQueueRequest& request : requests)
    {
        std::vector<float>& family_priorities = priorities.emplace_back();
        for (uint32_t index = 0; index < request.count; ++index)
        {
            const bool is_high = ChooseQueuePriority(index, request.count) < 0;
            family_priorities.push_back(is_high ? high_priority : normal_priority);
        }

        VkDeviceQueueCreateInfo queue = {};
        queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue.queueFamilyIndex = request.family;
        queue.queueCount = request.count;
        queue.pQueuePriorities = family_priorities.data();
        queues.push_back(queue);
    }

    const std::vector<const Capability*> capabilities = ListEnabledCapabilities(device);
    const std::vector<const char*> extensions = ListCapabilityExtensions(capabilities);
    FeatureChain enabled(ExtensionSet(extensions.begin(), extensions.end()));
    for (const Capability* capability : capabilities)
    {
        for (FeatureFlag flag : capability->features)
            flag(enabled) = VK_TRUE;
    }

    VkDeviceDeviceMemoryReportCreateInfoEXT reports = driver_memory.DescribeReports();
    reports.pNext = &enabled.features;

    VkDeviceCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.pNext = SupportsMemoryReports(device) ? static_cast<void*>(&reports) : &enabled.features;
    info.queueCreateInfoCount = static_cast<uint32_t>(queues.size());
    info.pQueueCreateInfos = queues.data();
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    const VkDevice logical_device = create_device(device, info);
    if (logical_device == VK_NULL_HANDLE)
        throw DriverError("Creating the Vulkan device gave no device");
    return {logical_device, [](VkDevice owned) { vkDestroyDevice(owned, nullptr); }};
}

}  // namespace chrono_compute
