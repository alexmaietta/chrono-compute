// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/vulkan/instance.h"

#include <algorithm>
#include <iterator>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"

namespace chrono_compute::device::backends::vulkan {
namespace {

constexpr uint32_t kRequiredApiVersion = VK_API_VERSION_1_3;
constexpr const char* kLibraryName = "chrono_compute";

struct LoadedInstance {
    VkInstance instance = VK_NULL_HANDLE;
    std::string unavailable;
};

bool HasInstanceExtension(std::string_view name) {
    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data());
    return std::any_of(
        extensions.begin(), extensions.end(),
        [name](const VkExtensionProperties& extension) { return name == extension.extensionName; });
}

LoadedInstance CreateInstance() {
    if (volkInitialize() != VK_SUCCESS) {
        return {VK_NULL_HANDLE, "no Vulkan loader was found"};
    }
    if (volkGetInstanceVersion() < kRequiredApiVersion) {
        return {VK_NULL_HANDLE, "the Vulkan loader is older than Vulkan 1.3"};
    }

    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.pApplicationName = kLibraryName;
    application.pEngineName = kLibraryName;
    application.apiVersion = kRequiredApiVersion;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &application;
    std::vector<const char*> extensions;
    if (HasInstanceExtension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    info.enabledExtensionCount = uint32_t(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    VkInstance instance = VK_NULL_HANDLE;
    const VkResult result = vkCreateInstance(&info, nullptr, &instance);
    if (result != VK_SUCCESS) {
        return {VK_NULL_HANDLE, DescribeFailure(result, "vkCreateInstance")};
    }
    volkLoadInstanceOnly(instance);
    return {instance, {}};
}

const LoadedInstance& GetLoadedInstance() {
    static const LoadedInstance kLoaded = [] {
        LoadedInstance created = CreateInstance();
        if (created.instance == VK_NULL_HANDLE) {
            util::Log(util::LogLevel::Debug, "Vulkan can't be used here: " + created.unavailable);
        }
        return created;
    }();
    return kLoaded;
}

std::vector<VkPhysicalDevice> ListPhysicalDevices() {
    VkInstance instance = LoadInstance();
    uint32_t count = 0;
    Check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(count);
    Check(vkEnumeratePhysicalDevices(instance, &count, devices.data()),
          "vkEnumeratePhysicalDevices");
    return devices;
}

std::optional<std::string> FindMissingRequirement(const FeatureChain& features,
                                                  const PropertyChain& properties,
                                                  const std::optional<QueueFamilies>& families) {
    if (properties.base.properties.apiVersion < kRequiredApiVersion) {
        return "Vulkan 1.3";
    }
    if (!families) {
        return "a compute queue";
    }
    if (!features.base.features.shaderInt64) {
        return "64-bit integers in kernels";
    }
    if (!features.v12.bufferDeviceAddress) {
        return "buffer device addresses";
    }
    if (!features.v12.timelineSemaphore) {
        return "timeline semaphores";
    }
    if (!features.v12.scalarBlockLayout) {
        return "the scalar block layout";
    }
    if (!features.v13.synchronization2) {
        return "synchronization2";
    }
    return std::nullopt;
}

AdapterType DescribeType(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return AdapterType::Discrete;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return AdapterType::Integrated;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return AdapterType::Virtual;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
            return AdapterType::Cpu;
        default:
            return AdapterType::Unknown;
    }
}

uint64_t MeasureDeviceMemory(VkPhysicalDevice device) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(device, &memory);
    uint64_t largest = 0;
    for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap) {
        if ((memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            largest = std::max<uint64_t>(largest, memory.memoryHeaps[heap].size);
        }
    }
    return largest;
}

Features DescribeFeatures(const FeatureChain& features, const PropertyChain& properties) {
    Features described;
    if (properties.v12.shaderDenormPreserveFloat32 && properties.v12.shaderRoundingModeRTEFloat32) {
        described.Add(Feature::DeterministicFloats);
    }
    if (features.base.features.shaderFloat64) {
        described.Add(Feature::Float64);
        if (properties.v12.shaderDenormPreserveFloat64) {
            described.Add(Feature::DeterministicDoubles);
        }
    }
    if (features.v12.shaderBufferInt64Atomics) {
        described.Add(Feature::Int64Atomics);
    }
    if (features.atomicFloat.shaderBufferFloat32AtomicAdd) {
        described.Add(Feature::FloatAtomics);
    }
    if (features.v12.storageBuffer8BitAccess && features.v12.shaderInt8) {
        described.Add(Feature::Storage8Bit);
    }
    if (features.v11.storageBuffer16BitAccess && features.base.features.shaderInt16) {
        described.Add(Feature::Storage16Bit);
    }
    if (ImportsHostMemory(features)) {
        described.Add(Feature::HostMemoryImport);
    }
    return described;
}

std::vector<uint32_t> ListWaveSizes(const PropertyChain& properties) {
    const uint32_t smallest = properties.v13.minSubgroupSize;
    const uint32_t largest = properties.v13.maxSubgroupSize;
    if (smallest == 0 || largest < smallest) {
        return {properties.v11.subgroupSize};
    }

    std::vector<uint32_t> sizes;
    for (uint32_t size = smallest; size <= largest; size *= 2) {
        sizes.push_back(size);
    }
    return sizes;
}

Limits DescribeLimits(const PropertyChain& properties) {
    const VkPhysicalDeviceLimits& native = properties.base.properties.limits;
    Limits limits;
    limits.maxBufferBytes = properties.v13.maxBufferSize;
    limits.maxParamBytes = native.maxPushConstantsSize;
    limits.maxGroupThreads = native.maxComputeWorkGroupInvocations;
    limits.waveSizes = ListWaveSizes(properties);
    return limits;
}

std::optional<AdapterInfo> DescribeAdapter(VkPhysicalDevice device, size_t ordinal) {
    const PropertyChain properties(device);
    const FeatureChain features(device);
    const std::optional<QueueFamilies> families = FindQueueFamilies(device);
    const std::string name = properties.base.properties.deviceName;
    if (const std::optional<std::string> missing =
            FindMissingRequirement(features, properties, families)) {
        util::Log(
            util::LogLevel::Debug,
            fmt::format("Vulkan adapter {} can't run chrono_compute without {}", name, *missing));
        return std::nullopt;
    }

    AdapterInfo adapter;
    adapter.backend = Backend::Vulkan;
    adapter.name = name;
    adapter.alias = fmt::format("vulkan:{}", ordinal);
    adapter.type = DescribeType(properties.base.properties.deviceType);
    adapter.addressSpace = AddressSpace::Device;
    std::copy(std::begin(properties.v11.deviceUUID), std::end(properties.v11.deviceUUID),
              adapter.uuid.begin());
    adapter.memoryBytes = MeasureDeviceMemory(device);
    adapter.features = DescribeFeatures(features, properties);
    adapter.limits = DescribeLimits(properties);
    adapter.driverVersion =
        fmt::format("{} {}", properties.v12.driverName, properties.v12.driverInfo);
    if (properties.v11.deviceLUIDValid) {
        adapter.luid.emplace();
        std::copy(std::begin(properties.v11.deviceLUID), std::end(properties.v11.deviceLUID),
                  adapter.luid->begin());
    }
    return adapter;
}

const char* NameResult(VkResult result) {
    switch (result) {
        case VK_NOT_READY:
            return "VK_NOT_READY";
        case VK_TIMEOUT:
            return "VK_TIMEOUT";
        case VK_ERROR_OUT_OF_HOST_MEMORY:
            return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY:
            return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED:
            return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST:
            return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_EXTENSION_NOT_PRESENT:
            return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT:
            return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER:
            return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_INVALID_SHADER_NV:
            return "VK_ERROR_INVALID_SHADER_NV";
        default:
            return nullptr;
    }
}

} // namespace

FeatureChain::FeatureChain(VkPhysicalDevice device) {
    base.pNext = &v11;
    v11.pNext = &v12;
    v12.pNext = &v13;
    if (HasDeviceExtension(device, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
        v13.pNext = &atomicFloat;
        extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }
    if (HasDeviceExtension(device, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }
    vkGetPhysicalDeviceFeatures2(device, &base);
}

PropertyChain::PropertyChain(VkPhysicalDevice device) {
    base.pNext = &v11;
    v11.pNext = &v12;
    v12.pNext = &v13;
    if (HasDeviceExtension(device, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) {
        v13.pNext = &hostImport;
    }
    vkGetPhysicalDeviceProperties2(device, &base);
}

VkInstance LoadInstance() {
    const LoadedInstance& loaded = GetLoadedInstance();
    if (loaded.instance == VK_NULL_HANDLE) {
        throw util::UnsupportedError("Vulkan can't be used here: " + loaded.unavailable);
    }
    return loaded.instance;
}

std::vector<AdapterInfo> ListAdapters() {
    if (GetLoadedInstance().instance == VK_NULL_HANDLE) {
        return {};
    }

    const std::vector<VkPhysicalDevice> devices = ListPhysicalDevices();
    std::vector<AdapterInfo> adapters;
    for (size_t ordinal = 0; ordinal < devices.size(); ++ordinal) {
        if (std::optional<AdapterInfo> adapter = DescribeAdapter(devices[ordinal], ordinal)) {
            adapters.push_back(std::move(*adapter));
        }
    }
    return adapters;
}

VkPhysicalDevice FindPhysicalDevice(const std::array<uint8_t, kUuidBytes>& uuid) {
    for (VkPhysicalDevice device : ListPhysicalDevices()) {
        const PropertyChain properties(device);
        if (std::equal(uuid.begin(), uuid.end(), std::begin(properties.v11.deviceUUID))) {
            return device;
        }
    }
    throw util::UnsupportedError("the Vulkan adapter is no longer present");
}

std::optional<QueueFamilies> FindQueueFamilies(VkPhysicalDevice device) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());

    std::optional<QueueFamily> compute;
    std::optional<QueueFamily> copy;
    bool computeDraws = false;
    for (uint32_t index = 0; index < count; ++index) {
        const VkQueueFlags flags = families[index].queueFlags;
        const bool computes = (flags & VK_QUEUE_COMPUTE_BIT) != 0;
        const bool draws = (flags & VK_QUEUE_GRAPHICS_BIT) != 0;
        const bool copiesOnly = (flags & VK_QUEUE_TRANSFER_BIT) != 0 && !computes && !draws;
        if (computes && (!compute || (draws && !computeDraws))) {
            compute = QueueFamily{index, families[index].queueCount};
            computeDraws = draws;
        }
        if (copiesOnly && !copy) {
            copy = QueueFamily{index, families[index].queueCount};
        }
    }

    if (!compute) {
        return std::nullopt;
    }
    return QueueFamilies{*compute, copy.value_or(*compute)};
}

bool HasDeviceExtension(VkPhysicalDevice device, std::string_view name) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data());
    return std::any_of(
        extensions.begin(), extensions.end(),
        [name](const VkExtensionProperties& extension) { return name == extension.extensionName; });
}

bool ImportsHostMemory(const FeatureChain& features) {
    const std::string_view name = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    return std::find(features.extensions.begin(), features.extensions.end(), name) !=
           features.extensions.end();
}

std::string DescribeFailure(VkResult result, std::string_view call) {
    if (const char* name = NameResult(result)) {
        return fmt::format("{} failed with {}", call, name);
    }
    return fmt::format("{} failed with VkResult {}", call, int(result));
}

void Check(VkResult result, std::string_view call) {
    if (result == VK_SUCCESS) {
        return;
    }

    const std::string message = DescribeFailure(result, call);
    if (result == VK_ERROR_DEVICE_LOST) {
        throw util::DeviceLostError(message);
    }
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw util::OutOfMemoryError(message);
    }
    throw util::Error(message);
}

} // namespace chrono_compute::device::backends::vulkan
