// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Allocation.h"

#include "chrono_compute/runtime/device/GpuSharing.h"

namespace chrono_compute {

void ReclaimMemory(const Device& device)
{
    if (const auto sharing = device.GetAttachments().Find<GpuSharing>())
        sharing->releases->Synchronize();
    device.ReleaseRetired();
}

}  // namespace chrono_compute
