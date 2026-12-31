// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanSharing.h"

#include "chrono_compute/runtime/backends/vulkan/VulkanPlatform.h"

namespace chrono_compute {

namespace {

#if defined(_WIN32)
using MemoryExportInfo = VkMemoryGetWin32HandleInfoKHR;
using SemaphoreExportInfo = VkSemaphoreGetWin32HandleInfoKHR;
using ExportMemoryFunction = PFN_vkGetMemoryWin32HandleKHR;
using ExportSemaphoreFunction = PFN_vkGetSemaphoreWin32HandleKHR;

constexpr VkStructureType memory_export_type = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
constexpr VkStructureType semaphore_export_type =
    VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
constexpr const char* export_memory_name = "vkGetMemoryWin32HandleKHR";
constexpr const char* export_semaphore_name = "vkGetSemaphoreWin32HandleKHR";
#else
using MemoryExportInfo = VkMemoryGetFdInfoKHR;
using SemaphoreExportInfo = VkSemaphoreGetFdInfoKHR;
using ExportMemoryFunction = PFN_vkGetMemoryFdKHR;
using ExportSemaphoreFunction = PFN_vkGetSemaphoreFdKHR;

constexpr VkStructureType memory_export_type = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
constexpr VkStructureType semaphore_export_type = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
constexpr const char* export_memory_name = "vkGetMemoryFdKHR";
constexpr const char* export_semaphore_name = "vkGetSemaphoreFdKHR";
#endif

template <typename Function>
Function LoadExport(VkDevice device, const char* name)
{
    return reinterpret_cast<Function>(vkGetDeviceProcAddr(device, name));
}

}  // namespace

std::vector<const char*> ListSharingExtensions()
{
#if defined(_WIN32)
    return {
        VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME
    };
#else
    return {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
#endif
}

SharedHandle ExportMemory(VkDevice device, VkDeviceMemory memory)
{
    MemoryExportInfo info = {};
    info.sType = memory_export_type;
    info.memory = memory;
    info.handleType = shared_memory_type;

    const auto export_memory = LoadExport<ExportMemoryFunction>(device, export_memory_name);
    NativeSharedHandle handle = {};
    Check(export_memory(device, &info, &handle), "Sharing the memory of a buffer");
    return SharedHandle(handle);
}

SharedHandle ExportSemaphore(VkDevice device, VkSemaphore semaphore)
{
    SemaphoreExportInfo info = {};
    info.sType = semaphore_export_type;
    info.semaphore = semaphore;
    info.handleType = shared_semaphore_type;

    const auto export_semaphore =
        LoadExport<ExportSemaphoreFunction>(device, export_semaphore_name);
    NativeSharedHandle handle = {};
    Check(export_semaphore(device, &info, &handle), "Sharing a timeline semaphore");
    return SharedHandle(handle);
}

}  // namespace chrono_compute
