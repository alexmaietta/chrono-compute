// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

static const int32_t volume_closest = 0;
static const int32_t volume_linear = 1;
static const uint32_t volume_max_indexable_voxel_count = 2147483647u;

static const uint32_t volume_leaf_count_slot = 0;
static const uint32_t volume_lower_count_slot = 1;
static const uint32_t volume_upper_count_slot = 2;
static const uint32_t volume_voxel_count_slot = 3;
static const uint32_t volume_count_slots = 4;

static const uint32_t volume_rebuild_success = 0u;
static const uint32_t volume_rebuild_leaf_capacity_exceeded = 1u << 0u;
static const uint32_t volume_rebuild_lower_capacity_exceeded = 1u << 1u;
static const uint32_t volume_rebuild_upper_capacity_exceeded = 1u << 2u;
static const uint32_t volume_rebuild_voxel_capacity_exceeded = 1u << 3u;
static const uint32_t volume_rebuild_invalid_input = 1u << 4u;

struct VolumePoints {
    DevicePointer<Vec3i> coords;
    DevicePointer<int32_t> mask;
    int32_t count;
    int32_t mask_count;
};

struct VolumeCapacity {
    uint32_t leaves;
    uint32_t lowers;
    uint32_t uppers;
    uint32_t voxels;
};

struct VolumeKeys {
    DevicePointer<uint64_t> leaves;
    DevicePointer<uint64_t> lowers;
    DevicePointer<uint64_t> uppers;
    DevicePointer<uint64_t> voxels;
    DevicePointer<int32_t> counts;
};

struct VolumeBuildData {
    uint64_t grid;
    uint64_t root_offset;
    uint64_t upper_offset;
    uint64_t lower_offset;
    uint64_t leaf_offset;
    VolumeKeys keys;
    DevicePointer<int32_t> leaf_active_counts;
    DevicePointer<int32_t> leaf_active_starts;
    DevicePointer<uint32_t> status;
    VolumeCapacity capacity;
    uint32_t grid_type;
    uint32_t value_size;
    uint32_t background[8];
};

struct VolumeInverseMap {
    float matrix[9];
    float translation[3];
};

}  // namespace chrono_compute
