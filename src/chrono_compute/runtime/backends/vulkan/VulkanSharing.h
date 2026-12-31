// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"
#include "chrono_compute/runtime/core/SharedHandle.h"

namespace chrono_compute {

#if defined(_WIN32)
inline constexpr VkExternalMemoryHandleTypeFlagBits shared_memory_type =
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
inline constexpr VkExternalSemaphoreHandleTypeFlagBits shared_semaphore_type =
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
inline constexpr VkExternalMemoryHandleTypeFlagBits shared_memory_type =
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
inline constexpr VkExternalSemaphoreHandleTypeFlagBits shared_semaphore_type =
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

std::vector<const char*> ListSharingExtensions();
SharedHandle ExportMemory(VkDevice device, VkDeviceMemory memory);
SharedHandle ExportSemaphore(VkDevice device, VkSemaphore semaphore);

}  // namespace chrono_compute
