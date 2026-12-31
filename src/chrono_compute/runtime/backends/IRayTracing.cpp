// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/IRayTracing.h"

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

size_t IAccelerationStructure::MeasureCopy(AccelerationStructureCopyMode mode) const
{
    if (mode == AccelerationStructureCopyMode::Compact)
        return GetCompactedSize();
    return GetMemorySize();
}

void IAccelerationStructure::RequireRoomForCopy(
    const IAccelerationStructure& source,
    AccelerationStructureCopyMode mode
) const
{
    const size_t copy_size = source.MeasureCopy(mode);
    if (GetMemorySize() < copy_size)
        throw ArgumentError(
            "Copying an acceleration structure needs {} bytes but the target has {}",
            copy_size,
            GetMemorySize()
        );
}

}  // namespace chrono_compute
