// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <vector>

#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "chrono_compute/spatial/bvh/BvhData.h"

namespace chrono_compute {

struct BvhTopologyInput {
    std::vector<Vec3> lowers;
    std::vector<Vec3> uppers;
    std::vector<int32_t> groups;
    BvhConstructor constructor;
    int32_t leaf_size;
};

struct BvhTopology {
    std::vector<BvhNode> nodes;
    std::vector<int32_t> parents;
    std::vector<int32_t> primitives;
};

BvhTopology BuildBvhTopology(const BvhTopologyInput& input);

}  // namespace chrono_compute
