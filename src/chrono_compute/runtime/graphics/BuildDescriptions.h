// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <variant>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"

namespace chrono_compute::graphics {

inline constexpr const char* acceleration_structure_memory_label = "acceleration structures";

using StructureDesc = std::variant<TriangleMeshDesc, BoxSetDesc>;

AccelerationStructureBuildOptions DescribeBuildOptions(const AccelerationStructureOptions& options);
void RequireUpdatable(const AccelerationStructureOptions& options);

TriangleMeshDesc DescribeStructure(
    const std::vector<TriangleGeometry>& geometries,
    const BottomLevelOptions& options
);
BoxSetDesc DescribeStructure(
    const std::vector<BoxGeometry>& geometries,
    const BottomLevelOptions& options
);
void RequireSameShape(const StructureDesc& built, const StructureDesc& refitted);

BufferRange LocateArray(const AnyArray& array);
std::vector<TriangleInput> LocateTriangles(
    const std::vector<TriangleGeometry>& geometries,
    const Device& device
);

}  // namespace chrono_compute::graphics
