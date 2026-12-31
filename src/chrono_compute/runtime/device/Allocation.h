// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Device.h"

namespace chrono_compute {

void ReclaimMemory(const Device& device);

template <typename Create>
auto AllocateMemory(const Device& device, const Create& create)
{
    try
    {
        return create();
    }
    catch (const OutOfMemoryError&)
    {
        ReclaimMemory(device);
    }

    try
    {
        return create();
    }
    catch (const OutOfMemoryError& error)
    {
        throw OutOfMemoryError("{}\n{}", error.what(), device.GetMemoryReport().ToString());
    }
}

}  // namespace chrono_compute
