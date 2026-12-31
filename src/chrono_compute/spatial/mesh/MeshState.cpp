// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/mesh/MeshState.h"

#include <algorithm>
#include <cstddef>
#include <limits>

#include "MeshBuild_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/Scan.h"

namespace chrono_compute {

namespace {

constexpr size_t corner_count = 3;

int32_t CountNodes(int32_t face_count)
{
    return face_count > 0 ? 2 * face_count - 1 : 0;
}

int32_t FindRootNode(int32_t face_count)
{
    return face_count > 1 ? face_count : 0;
}

void RequireValidInput(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const MeshOptions& options
)
{
    const DataType& index_type = indices.GetDtype();
    const bool has_index_type = index_type == dtype_for<int32_t> ||
                                index_type == dtype_for<uint32_t> ||
                                index_type == dtype_for<uint16_t>;
    if (!has_index_type || indices.GetShape().size() != 1)
        throw ArgumentError(
            "Mesh indices are a list of int32, uint32 or uint16, not {} dimensions of {}",
            indices.GetShape().size(),
            index_type.GetName()
        );
    if (indices.GetSize() % corner_count != 0)
        throw ArgumentError(
            "A mesh needs three indices per triangle but was given {}", indices.GetSize()
        );
    if (options.velocities)
        RequireSameSize(points, *options.velocities, "velocities");
    if (options.groups && options.groups->GetSize() != static_cast<size_t>(CountFaces(indices)))
        throw ArgumentError(
            "A mesh needs one group for each of its {} triangles, not {}",
            CountFaces(indices),
            options.groups->GetSize()
        );
    if (options.support_point_ranges && !options.support_refit)
        throw ArgumentError("A mesh with support_point_ranges needs support_refit too");
    if (options.track_growth && !options.support_refit)
        throw ArgumentError("A mesh with track_growth needs support_refit too");
}

MeshIndices DescribeIndices(const AnyArray& indices)
{
    const bool is_short = indices.GetDtype() == dtype_for<uint16_t>;
    const uint32_t value_mask =
        is_short ? std::numeric_limits<uint16_t>::max() : std::numeric_limits<uint32_t>::max();
    return {
        indices.GetPtr(),
        static_cast<int32_t>(indices.GetSize()),
        indices.GetStrides()[0],
        value_mask,
        0
    };
}

Bvh BuildFaceBvh(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const MeshOptions& options,
    const Stream& stream
)
{
    const int32_t face_count = CountFaces(indices);
    const Array<Vec3> lowers = Empty<Vec3>({face_count}, points.GetDevice());
    const Array<Vec3> uppers = Empty<Vec3>({face_count}, points.GetDevice());

    LaunchFaceBounds(points, indices, lowers, uppers, stream);
    return Bvh(
        lowers,
        uppers,
        stream,
        {options.bvh_constructor,
         options.groups,
         options.bvh_leaf_size,
         options.group_count,
         options.track_growth}
    );
}

std::optional<Array<MeshMoments>> ReserveMoments(
    const AnyArray& indices,
    const MeshOptions& options
)
{
    if (!options.support_winding_number)
        return std::nullopt;
    return Empty<MeshMoments>({CountNodes(CountFaces(indices))}, indices.GetDevice());
}

std::optional<PointFaceLists> ReservePointFaces(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const MeshOptions& options
)
{
    if (!options.support_point_ranges)
        return std::nullopt;

    const int32_t point_count = static_cast<int32_t>(points.GetSize());
    const int32_t corners = static_cast<int32_t>(indices.GetSize());
    return PointFaceLists{
        Empty<int32_t>({point_count + 1}, points.GetDevice()),
        Empty<int32_t>({corners}, points.GetDevice()),
        Empty<uint32_t>({CountNodes(CountFaces(indices))}, points.GetDevice())
    };
}

Array<Vec3> ViewRestVelocities(const Array<MeshData>& mesh, int32_t point_count)
{
    const size_t offset = mesh.GetOffset() + offsetof(MeshData, rest_velocity);
    return Array<Vec3>(AnyArray(mesh.GetBuffer(), dtype_for<Vec3>, {point_count}, {0}, offset));
}

}  // namespace

MeshData DescribeTriangles(const Array<Vec3>& points, const AnyArray& indices)
{
    MeshData mesh = {};
    mesh.points = points;
    mesh.indices = DescribeIndices(indices);
    return mesh;
}

MeshData MeshState::Describe() const
{
    MeshData mesh = DescribeTriangles(points, indices);
    mesh.velocities = velocities ? *velocities : ViewRestVelocities(data, points.GetShape()[0]);
    mesh.total_edge_length = total_edge_length.GetPtr();
    if (moments)
        mesh.moments = moments->GetPtr();
    mesh.bvh = bvh.GetId();
    return mesh;
}

void MeshState::ReleaseRefitData(const Stream& stream)
{
    bvh.ReleaseRefitData(stream);
    total_edge_length = Clone(total_edge_length, stream);
    edge_sums.reset();
    data.Assign({Describe()}, stream);
}

void MeshState::RefitGroups(const Array<Bool>& mask, const Stream& stream) const
{
    const Array<uint32_t> marks = bvh.MarkGroups(mask, stream);
    const MeshData mesh = Describe();
    const int32_t face_count = CountFaces(indices);
    if (moments)
        Launch(
            RefitChosenFacesAndMoments, face_count, {mesh, mask, marks, edge_sums->GetPtr()}, stream
        );
    else
        Launch(RefitChosenFaces, face_count, {mesh, mask, marks, edge_sums->GetPtr()}, stream);
}

int32_t CountFaces(const AnyArray& indices)
{
    return static_cast<int32_t>(indices.GetSize() / corner_count);
}

void RequireSameSize(const Array<Vec3>& points, const Array<Vec3>& replacement, const char* name)
{
    if (replacement.GetSize() != points.GetSize())
        throw ArgumentError(
            "A mesh with {} points needs as many {}, not {}",
            points.GetSize(),
            name,
            replacement.GetSize()
        );
}

void RequireRefit(const MeshState& state)
{
    if (!state.edge_sums)
        throw ArgumentError(
            "A mesh built without support_refit cannot be refitted or rebuilt, set its topology "
            "instead"
        );
}

void LaunchFaceBounds(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const Array<Vec3>& lowers,
    const Array<Vec3>& uppers,
    const Stream& stream
)
{
    const MeshData mesh = DescribeTriangles(points, indices);
    Launch(BoundFaces, CountFaces(indices), {mesh, lowers, uppers}, stream);
}

void ListFacesAroundPoints(MeshState& state, const Stream& stream)
{
    if (!state.point_faces)
        return;

    PointFaceLists& lists = *state.point_faces;
    lists.marks.Zero(stream);

    const MeshData mesh = state.Describe();
    const int32_t face_count = CountFaces(state.indices);
    const Array<int32_t> counts = Zeros<int32_t, 1>(lists.offsets.GetShape(), stream);
    Launch(CountPointFaces, face_count, {mesh, counts}, stream);
    utils::ArrayScan(counts, lists.offsets, stream, utils::ScanKind::Exclusive);
    Launch(ListPointFaces, face_count, {mesh, lists.Describe(), counts}, stream);
}

void LaunchRefit(const MeshState& state, const Stream& stream)
{
    const MeshData mesh = state.Describe();
    const int32_t face_count = CountFaces(state.indices);
    if (state.moments)
        Launch(RefitBoundsAndMoments, face_count, {mesh, state.edge_sums->GetPtr()}, stream);
    else
        Launch(RefitFaces, face_count, {mesh, state.edge_sums->GetPtr()}, stream);
}

MeshState BuildMeshState(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const MeshOptions& options,
    const Array<MeshData>& data,
    const Stream& stream
)
{
    const ScopedMemoryLabel label("mesh");
    RequireSameDevice(stream.GetDevice(), points.GetDevice());
    RequireValidInput(points, indices, options);

    const int32_t face_count = CountFaces(indices);
    const Array<float> edge_sums = Zeros<float>({std::max(CountNodes(face_count), 1)}, stream);
    const int32_t root = FindRootNode(face_count);

    MeshState state = {
        points,
        options.velocities,
        indices,
        BuildFaceBvh(points, indices, options, stream),
        options.bvh_leaf_size,
        edge_sums,
        edge_sums[ArraySlice{root, root + 1}],
        ReserveMoments(indices, options),
        ReservePointFaces(points, indices, options),
        data,
    };
    ListFacesAroundPoints(state, stream);
    state.data.Assign({state.Describe()}, stream);
    LaunchRefit(state, stream);
    if (!options.support_refit)
        state.ReleaseRefitData(stream);
    return state;
}

}  // namespace chrono_compute
