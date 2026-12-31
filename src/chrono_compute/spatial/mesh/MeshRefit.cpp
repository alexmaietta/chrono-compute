// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <unordered_set>
#include <vector>

#include "MeshBuild_kernels.h"
#include "chrono_compute/runtime/array/GroupedRows.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/mesh/MeshState.h"
#include "chrono_compute/spatial/mesh/kernels/MeshRefitRow.h"

namespace chrono_compute {

namespace {

template <typename Parameters>
void LaunchBatchedRefit(
    const TypedKernel<Parameters>& kernel,
    const std::vector<const MeshState*>& states,
    const Stream& stream
)
{
    GroupedRows<MeshRefitRow> rows(mesh_refit_group_size);
    for (const MeshState* state : states)
        rows.Add({state->data.GetPtr(), state->edge_sums->GetPtr()}, CountFaces(state->indices));
    rows.Launch(kernel, stream);
}

void RequirePointRange(const MeshState& state, int32_t first, int32_t count)
{
    if (!state.point_faces)
        throw ArgumentError(
            "Refitting a range of points needs a mesh built with support_point_ranges"
        );

    const int64_t point_count = static_cast<int64_t>(state.points.GetSize());
    const bool is_inside = first >= 0 && count >= 0 && int64_t{first} + count <= point_count;
    if (!is_inside)
        throw ArgumentError(
            "A range of {} points from point {} isn't inside a mesh of {} points",
            count,
            first,
            point_count
        );
}

}  // namespace

void Mesh::SetPointRange(int32_t first, const Array<Vec3>& points, const Stream& stream)
{
    RequireSameDevice(GetDevice(), points.GetDevice());
    const int32_t count = static_cast<int32_t>(points.GetSize());
    RequirePointRange(*m_state, first, count);

    Copy(m_state->points, points, stream, first, 0, points.GetSize());
    RefitPointRange(first, count, stream);
}

void Mesh::Refit(const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequireRefit(*m_state);

    LaunchRefit(*m_state, stream);
    ++m_state->revision;
}

void Mesh::RefitPointRange(int32_t first, int32_t count, const Stream& stream)
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RequirePointRange(*m_state, first, count);
    if (count == 0)
        return;

    const MeshData mesh = m_state->Describe();
    const MeshPointFaces faces = m_state->point_faces->Describe();
    Launch(MarkPointFaces, count, {mesh, faces, first, count}, stream);
    if (m_state->moments)
        Launch(
            RefitPointFacesAndMoments,
            count,
            {mesh, faces, first, count, m_state->edge_sums->GetPtr()},
            stream
        );
    else
        Launch(
            RefitPointFaces,
            count,
            {mesh, faces, first, count, m_state->edge_sums->GetPtr()},
            stream
        );

    ++m_state->revision;
}

void Mesh::Rebuild(const Stream& stream, const std::optional<BvhConstructor>& constructor)
{
    RequireSameDevice(stream.GetDevice(), GetDevice());
    RequireRefit(*m_state);

    Bvh& bvh = m_state->bvh;
    LaunchFaceBounds(m_state->points, m_state->indices, bvh.GetLowers(), bvh.GetUppers(), stream);
    bvh.Rebuild(stream, constructor);
    ListFacesAroundPoints(*m_state, stream);
    LaunchRefit(*m_state, stream);
    ++m_state->revision;
    ++m_state->topology_revision;
}

void Mesh::RefitGroups(const Array<Bool>& mask, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), GetDevice());
    RequireRefit(*m_state);

    m_state->RefitGroups(mask, stream);
    ++m_state->revision;
}

void Mesh::RebuildGroups(const Array<Bool>& mask, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), GetDevice());
    RequireRefit(*m_state);
    if (SupportsPointRanges())
        throw UnsupportedError(
            "A mesh built with support_point_ranges cannot rebuild some groups, rebuild it whole"
        );

    Bvh& bvh = m_state->bvh;
    LaunchFaceBounds(m_state->points, m_state->indices, bvh.GetLowers(), bvh.GetUppers(), stream);
    bvh.RebuildGroups(mask, stream);
    m_state->RefitGroups(mask, stream);
    ++m_state->revision;
    ++m_state->topology_revision;
}

void RefitMeshes(const std::vector<Mesh>& meshes, const Stream& stream)
{
    std::unordered_set<uint64_t> ids;
    std::vector<const MeshState*> plain;
    std::vector<const MeshState*> with_moments;
    for (const Mesh& mesh : meshes)
    {
        RequireSameDevice(stream.GetDevice(), mesh.GetDevice());
        RequireRefit(*mesh.m_state);
        const bool is_repeated = !ids.insert(mesh.GetId()).second;
        if (is_repeated)
            throw ArgumentError("A batch lists the same mesh twice");
        (mesh.SupportsWindingNumber() ? with_moments : plain).push_back(mesh.m_state.get());
    }

    LaunchBatchedRefit(RefitBatchedFaces, plain, stream);
    LaunchBatchedRefit(RefitBatchedBoundsAndMoments, with_moments, stream);
    for (const Mesh& mesh : meshes)
        ++mesh.m_state->revision;
}

}  // namespace chrono_compute
