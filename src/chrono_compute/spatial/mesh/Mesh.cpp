// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/mesh/Mesh.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/spatial/mesh/MeshState.h"

namespace chrono_compute {

Mesh::Mesh(Array<Vec3> points, AnyArray indices, const Stream& stream, MeshOptions options)
    : m_state(
          std::make_shared<MeshState>(BuildMeshState(
              points,
              indices,
              options,
              Empty<MeshData>({1}, points.GetDevice()),
              stream
          ))
      )
{
}

uint64_t Mesh::GetId() const
{
    return m_state->data.GetPtr().address;
}

Mesh::operator DevicePointer<MeshData>() const
{
    return m_state->data.GetPtr();
}

const Device& Mesh::GetDevice() const
{
    return m_state->points.GetDevice();
}

const Array<Vec3>& Mesh::GetPoints() const
{
    return m_state->points;
}

const std::optional<Array<Vec3>>& Mesh::GetVelocities() const
{
    return m_state->velocities;
}

const AnyArray& Mesh::GetIndices() const
{
    return m_state->indices;
}

const std::optional<Array<int32_t>>& Mesh::GetGroups() const
{
    return m_state->bvh.GetGroups();
}

std::optional<int32_t> Mesh::GetGroupCount() const
{
    return m_state->bvh.GetGroupCount();
}

const std::optional<Array<int32_t>>& Mesh::GetGroupRoots() const
{
    return m_state->bvh.GetGroupRoots();
}

bool Mesh::SupportsWindingNumber() const
{
    return m_state->moments.has_value();
}

bool Mesh::SupportsPointRanges() const
{
    return m_state->point_faces.has_value();
}

bool Mesh::SupportsRefit() const
{
    return m_state->edge_sums.has_value();
}

bool Mesh::TracksGrowth() const
{
    return m_state->bvh.TracksGrowth();
}

BvhConstructor Mesh::GetBvhConstructor() const
{
    return m_state->bvh.GetConstructor();
}

uint64_t Mesh::GetRevision() const
{
    return m_state->revision;
}

StructureContents Mesh::ListContents() const
{
    StructureContents contents = {{GetPoints()}, {GetRevision()}};
    if (GetVelocities())
        contents.arrays.push_back(*GetVelocities());
    return contents;
}

uint64_t Mesh::GetTopologyRevision() const
{
    return m_state->topology_revision;
}

void Mesh::SetPoints(Array<Vec3> points, const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireSameDevice(GetDevice(), points.GetDevice());
    RequireSameSize(m_state->points, points, "new points");
    RequireRefit(*m_state);

    m_state->points = std::move(points);
    m_state->data.Assign({m_state->Describe()}, stream);
    Refit(stream);
}

void Mesh::SetVelocities(Array<Vec3> velocities, const Stream& stream)
{
    RequireSameDevice(GetDevice(), velocities.GetDevice());
    RequireSameSize(m_state->points, velocities, "velocities");

    m_state->velocities = std::move(velocities);
    m_state->data.Assign({m_state->Describe()}, stream);
}

void Mesh::SetTopology(
    Array<Vec3> points,
    AnyArray indices,
    const Stream& stream,
    MeshTopologyOptions options
)
{
    if (stream.IsCapturing())
        throw UnsupportedError(
            "Setting the topology of a mesh cannot be captured, write into its arrays and rebuild "
            "it instead"
        );
    RequireSameDevice(GetDevice(), points.GetDevice());

    const MeshOptions build_options = {
        options.velocities ? options.velocities : m_state->velocities,
        SupportsWindingNumber(),
        SupportsPointRanges(),
        SupportsRefit(),
        options.bvh_constructor.value_or(GetBvhConstructor()),
        m_state->bvh_leaf_size,
        options.groups ? options.groups : GetGroups(),
        options.group_count ? options.group_count : GetGroupCount(),
        TracksGrowth(),
    };
    MeshState replacement = BuildMeshState(points, indices, build_options, m_state->data, stream);
    replacement.revision = m_state->revision + 1;
    replacement.topology_revision = m_state->topology_revision + 1;
    *m_state = std::move(replacement);
}

void Mesh::MeasureGrowth(const Array<float>& growth, const Stream& stream) const
{
    m_state->bvh.MeasureGrowth(growth, stream);
}

}  // namespace chrono_compute
