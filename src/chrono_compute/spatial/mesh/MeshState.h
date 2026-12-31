// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "chrono_compute/spatial/mesh/MeshData.h"

namespace chrono_compute {

struct PointFaceLists {
    Array<int32_t> offsets;
    Array<int32_t> positions;
    Array<uint32_t> marks;

    MeshPointFaces Describe() const
    {
        return {offsets, positions, marks};
    }
};

struct MeshState {
    Array<Vec3> points;
    std::optional<Array<Vec3>> velocities;
    AnyArray indices;
    Bvh bvh;
    int32_t bvh_leaf_size;
    std::optional<Array<float>> edge_sums;
    Array<float> total_edge_length;
    std::optional<Array<MeshMoments>> moments;
    std::optional<PointFaceLists> point_faces;
    Array<MeshData> data;
    uint64_t revision = 0;
    uint64_t topology_revision = 0;

    MeshData Describe() const;
    void ReleaseRefitData(const Stream& stream);
    void RefitGroups(const Array<Bool>& mask, const Stream& stream) const;
};

int32_t CountFaces(const AnyArray& indices);
void RequireSameSize(const Array<Vec3>& points, const Array<Vec3>& replacement, const char* name);
void RequireRefit(const MeshState& state);
void LaunchFaceBounds(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const Array<Vec3>& lowers,
    const Array<Vec3>& uppers,
    const Stream& stream
);
void ListFacesAroundPoints(MeshState& state, const Stream& stream);
void LaunchRefit(const MeshState& state, const Stream& stream);
MeshState BuildMeshState(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const MeshOptions& options,
    const Array<MeshData>& data,
    const Stream& stream
);

}  // namespace chrono_compute
