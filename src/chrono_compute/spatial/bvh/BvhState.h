// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "chrono_compute/spatial/bvh/BvhData.h"

namespace chrono_compute {

struct Bvh::State {
    Array<Vec3> lowers;
    Array<Vec3> uppers;
    std::optional<Array<int32_t>> groups;
    int32_t leaf_size;
    int32_t item_count;
    std::optional<int32_t> group_count;
    BvhConstructor constructor;
    Array<BvhNode> nodes;
    Array<int32_t> parents;
    Array<uint32_t> visits;
    Array<int32_t> primitives;
    Array<BvhData> data;
    std::optional<Array<uint64_t>> sort_keys = std::nullopt;
    std::optional<Array<int32_t>> sort_items = std::nullopt;
    std::optional<Array<int32_t>> group_roots = std::nullopt;
    std::optional<BvhGrowthBuffers> growth = std::nullopt;
    std::optional<Array<uint32_t>> group_marks = std::nullopt;
    uint64_t revision = 0;
};

struct MortonLayout {
    int32_t axis_bits;
    int32_t key_bits;
};

MortonLayout ChooseMortonLayout(const BvhData& bvh);

}  // namespace chrono_compute
