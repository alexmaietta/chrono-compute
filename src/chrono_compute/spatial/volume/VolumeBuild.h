// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <optional>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "chrono_compute/spatial/volume/VolumeGrid.h"

namespace chrono_compute {

struct VolumeBuildPoints {
    Array<Vec3i> coords;
    std::optional<Array<int32_t>> mask;
    Array<uint32_t> status;
};

struct GridLayout {
    uint64_t root_offset;
    uint64_t upper_offset;
    uint64_t lower_offset;
    uint64_t leaf_offset;
    uint64_t size;
};

struct RebuildableVolumeGrid {
    Array<uint8_t> data;
    std::shared_ptr<const VolumeGridHeader> header;
};

GridLayout PlanGridLayout(uint32_t grid_type, const VolumeCapacity& capacity);
GridLayout ReadGridLayout(const VolumeGridHeader& header);
VolumeCapacity ReadCapacity(const VolumeGridHeader& header);
Array<uint8_t> AllocateGrid(
    const GridLayout& layout,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const Stream& stream
);
std::shared_ptr<const VolumeGridHeader> DescribeRebuildableHeader(
    const GridLayout& layout,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const VolumeCapacity& capacity
);
VolumeInverseMap DescribeInverseMap(const VolumeTransform& transform);

VolumeGridKind DescribeIndexGrid(uint32_t grid_type);
VolumeGridKind DescribeValueGrid(const VolumeValue& background);

Array<Vec3i> LocateVolumePoints(
    const AnyArray& points,
    const VolumeTransform& transform,
    const Stream& stream
);

Array<uint8_t> BuildVolumeGrid(
    const VolumeBuildPoints& points,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const Stream& stream
);
RebuildableVolumeGrid AllocateRebuildableGrid(
    const VolumeBuildPoints& points,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const VolumeCapacity& capacity,
    const Stream& stream
);
void RebuildVolumeGrid(
    const Array<uint8_t>& data,
    const VolumeGridHeader& header,
    const VolumeBuildPoints& points,
    const Stream& stream
);

}  // namespace chrono_compute
