// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <volk.h>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

inline void Check(VkResult result, const char* action)
{
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        throw OutOfMemoryError("{} failed, the device is out of memory", action);
    if (result == VK_ERROR_DEVICE_LOST)
        throw DeviceLostError("{} failed, the device was lost", action);
    if (result != VK_SUCCESS)
        throw DriverError("{} failed with Vulkan error {}", action, static_cast<int>(result));
}

}  // namespace chrono_compute
