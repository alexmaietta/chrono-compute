// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "chrono_compute/spatial/mesh/MeshData.h"

namespace chrono_compute {

struct MeshOptions {
    std::optional<Array<Vec3>> velocities;
    bool support_winding_number = false;
    bool support_point_ranges = false;
    bool support_refit = true;
    BvhConstructor bvh_constructor = BvhConstructor::Lbvh;
    int32_t bvh_leaf_size = 4;
    std::optional<Array<int32_t>> groups;
    std::optional<int32_t> group_count;
    bool track_growth = false;
};

struct MeshTopologyOptions {
    std::optional<Array<Vec3>> velocities = std::nullopt;
    std::optional<Array<int32_t>> groups = std::nullopt;
    std::optional<BvhConstructor> bvh_constructor = std::nullopt;
    std::optional<int32_t> group_count = std::nullopt;
};

struct MeshState;

class Mesh {
  public:
    Mesh(Array<Vec3> points, AnyArray indices, const Stream& stream, MeshOptions options = {});

    uint64_t GetId() const;
    operator DevicePointer<MeshData>() const;
    const Device& GetDevice() const;
    const Array<Vec3>& GetPoints() const;
    const std::optional<Array<Vec3>>& GetVelocities() const;
    const AnyArray& GetIndices() const;
    const std::optional<Array<int32_t>>& GetGroups() const;
    std::optional<int32_t> GetGroupCount() const;
    const std::optional<Array<int32_t>>& GetGroupRoots() const;
    bool SupportsWindingNumber() const;
    bool SupportsPointRanges() const;
    bool SupportsRefit() const;
    bool TracksGrowth() const;
    BvhConstructor GetBvhConstructor() const;
    uint64_t GetRevision() const;
    StructureContents ListContents() const;
    uint64_t GetTopologyRevision() const;

    void SetPoints(Array<Vec3> points, const Stream& stream);
    void SetPointRange(int32_t first, const Array<Vec3>& points, const Stream& stream);
    void SetVelocities(Array<Vec3> velocities, const Stream& stream);
    void SetTopology(
        Array<Vec3> points,
        AnyArray indices,
        const Stream& stream,
        MeshTopologyOptions options = {}
    );
    void Refit(const Stream& stream);
    void RefitPointRange(int32_t first, int32_t count, const Stream& stream);
    void Rebuild(
        const Stream& stream,
        const std::optional<BvhConstructor>& constructor = std::nullopt
    );
    void RefitGroups(const Array<Bool>& mask, const Stream& stream);
    void RebuildGroups(const Array<Bool>& mask, const Stream& stream);
    void MeasureGrowth(const Array<float>& growth, const Stream& stream) const;

  private:
    friend void RefitMeshes(const std::vector<Mesh>& meshes, const Stream& stream);

    std::shared_ptr<MeshState> m_state;
};

void RefitMeshes(const std::vector<Mesh>& meshes, const Stream& stream);
MeshData DescribeTriangles(const Array<Vec3>& points, const AnyArray& indices);

}  // namespace chrono_compute
