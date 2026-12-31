// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/spatial/mesh/MeshData.h"

namespace chrono_compute {

static const int32_t mesh_refit_group_size = 64;

struct MeshRefitRow {
    DevicePointer<MeshData> mesh;
    DevicePointer<float> edge_sums;
};

}  // namespace chrono_compute
