// SPDX-License-Identifier: BSD-3-Clause

#pragma once

namespace chrono_compute {

[ForceInline]
RaytracingAccelerationStructure FindAccelerationStructure(uint64_t handle)
{
    __target_switch
    {
    case metal:
        return *(*(RaytracingAccelerationStructure.Handle*)handle);
    default:
        return RaytracingAccelerationStructure(handle);
    }
}

}  // namespace chrono_compute
