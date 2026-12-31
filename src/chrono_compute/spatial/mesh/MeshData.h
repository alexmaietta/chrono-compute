// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

struct MeshMoments {
    Vec3 center;
    float area;
    Vec3 normal;
    Mat33 first;
    Mat33 second[3];
};

struct MeshPointFaces {
    ArrayView<int32_t> offsets;
    ArrayView<int32_t> positions;
    ArrayView<uint32_t> marks;
};

struct MeshIndices {
    uint64_t address;
    int32_t count;
    int32_t stride;
    uint32_t value_mask;
    int32_t padding;
};

struct MeshData {
    GradArrayView<Vec3> points;
    GradArrayView<Vec3> velocities;
    MeshIndices indices;
    DevicePointer<float> total_edge_length;
    DevicePointer<MeshMoments> moments;
    uint64_t bvh;
    Vec3 rest_velocity;
    int32_t padding;
};

}  // namespace chrono_compute
