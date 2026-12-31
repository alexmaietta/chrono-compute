// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/math/Matrices.slang"
#include "chrono_compute/runtime/array/GroupedRows.slang"
#include "chrono_compute/spatial/mesh/MeshFace.slang"
#include "chrono_compute/spatial/bvh/kernels/BvhClimb.slang"
#include "chrono_compute/spatial/mesh/kernels/MeshRefitRow.h"

NodeBounds BoundFace(MeshFace corners)
{
    NodeBounds bounds = {corners.FindLower(), corners.FindUpper()};
    return bounds;
}

float MeasureEdges(MeshFace corners)
{
    return length(corners.a - corners.b) + length(corners.a - corners.c) +
           length(corners.b - corners.c);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void BoundFaces(uniform MeshData mesh,
                uniform ArrayView<Vec3> lowers,
                uniform ArrayView<Vec3> uppers,
                uint3 thread: SV_DispatchThreadID)
{
    int face = int(thread.x);
    if (face >= mesh.CountFaces())
        return;

    NodeBounds bounds = BoundFace(mesh.LoadFace(face));
    lowers[face] = bounds.lower;
    uppers[face] = bounds.upper;
}

struct FaceClimber : BvhClimber {
    MeshData mesh;
    BvhData bvh;
    DevicePointer<float> edge_sums;

    float LoadEdgeSum(int node)
    {
        return LoadCoherently<float, 1>(edge_sums + node);
    }

    void StoreEdgeSum(int node, float sum)
    {
        StoreCoherently<float, 1>(edge_sums + node, sum);
    }

    void WriteLeaf(int leaf)
    {
        BvhNode node = bvh.nodes[leaf];
        NodeBounds bounds = {Vec3(bvh_infinity), Vec3(-bvh_infinity)};
        float edge_sum = 0.0;
        for (int position = node.GetFirstItem(); position < node.GetEndItem(); ++position)
        {
            MeshFace corners = mesh.LoadFace(bvh.primitives[position]);
            edge_sum += MeasureEdges(corners);
            bounds.Include(BoundFace(corners));
        }
        StoreNodeBounds(bvh, leaf, bounds);
        StoreEdgeSum(leaf, edge_sum);
    }

    void WriteInner(int node)
    {
        BvhNode inner = bvh.nodes[node];
        StoreNodeBounds(bvh, node, UniteChildren(bvh, node));
        StoreEdgeSum(node, LoadEdgeSum(inner.GetLeft()) + LoadEdgeSum(inner.GetRight()));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitFaces(uniform MeshData mesh,
                uniform DevicePointer<float> edge_sums,
                uint3 thread: SV_DispatchThreadID)
{
    BvhData bvh = mesh.LoadBvh();
    int leaf = int(thread.x);
    if (leaf >= bvh.item_count)
        return;

    FaceClimber climber = {mesh, bvh, edge_sums};
    ClimbFromLeaf(bvh, leaf, climber);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CountPointFaces(uniform MeshData mesh, uniform ArrayView<int> counts, uint3 thread: SV_DispatchThreadID)
{
    int face = int(thread.x);
    if (face >= mesh.CountFaces())
        return;

    for (int corner = 0; corner < 3; ++corner)
        InterlockedAdd(*counts.Locate(mesh.indices[3 * face + corner]), 1);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ListPointFaces(uniform MeshData mesh,
                    uniform MeshPointFaces faces,
                    uniform ArrayView<int> counts,
                    uint3 thread: SV_DispatchThreadID)
{
    BvhData bvh = mesh.LoadBvh();
    int position = int(thread.x);
    if (position >= bvh.item_count)
        return;

    int face = bvh.primitives[position];
    for (int corner = 0; corner < 3; ++corner)
    {
        int point = mesh.indices[3 * face + corner];
        int remaining;
        InterlockedAdd(*counts.Locate(point), -1, remaining);
        faces.positions[faces.offsets[point] + remaining - 1] = position;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void MarkPointFaces(uniform MeshData mesh,
                    uniform MeshPointFaces faces,
                    uniform int first_point,
                    uniform int point_count,
                    uint3 thread: SV_DispatchThreadID)
{
    if (int(thread.x) >= point_count)
        return;

    BvhData bvh = mesh.LoadBvh();
    int point = first_point + int(thread.x);
    for (int slot = faces.offsets[point]; slot < faces.offsets[point + 1]; ++slot)
        MarkPathFromLeaf(bvh, faces.marks, faces.positions[slot]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitPointFaces(uniform MeshData mesh,
                     uniform MeshPointFaces faces,
                     uniform int first_point,
                     uniform int point_count,
                     uniform DevicePointer<float> edge_sums,
                     uint3 thread: SV_DispatchThreadID)
{
    if (int(thread.x) >= point_count)
        return;

    BvhData bvh = mesh.LoadBvh();
    int point = first_point + int(thread.x);
    FaceClimber climber = {mesh, bvh, edge_sums};
    for (int slot = faces.offsets[point]; slot < faces.offsets[point + 1]; ++slot)
        ClimbFromMarkedLeaf(bvh, faces.marks, faces.positions[slot], climber);
}

MeshMoments MeasureFaceMoments(MeshFace corners)
{
    MeshMoments moments;
    moments.center = (corners.a + corners.b + corners.c) / 3.0;
    moments.normal = 0.5 * corners.FindAreaNormal();
    moments.area = length(moments.normal);
    moments.first = float3x3(0.0);

    Vec3 to_a = corners.a - moments.center;
    Vec3 to_b = corners.b - moments.center;
    Vec3 to_c = corners.c - moments.center;
    float3x3 spread = Outer(to_a, to_a) + Outer(to_b, to_b) + Outer(to_c, to_c);
    for (int axis = 0; axis < 3; ++axis)
        moments.second[axis] = spread * (moments.normal[axis] / 12.0);
    return moments;
}

MeshMoments ShiftMoments(MeshMoments child, Vec3 center)
{
    Vec3 shift = child.center - center;
    MeshMoments shifted = child;
    shifted.center = center;
    shifted.first = child.first + Outer(child.normal, shift);

    float3x3 spread = Outer(shift, shift);
    for (int axis = 0; axis < 3; ++axis)
    {
        Vec3 row = child.first[axis];
        float3x3 cross_terms = Outer(row, shift) + Outer(shift, row);
        shifted.second[axis] = child.second[axis] + cross_terms + spread * child.normal[axis];
    }
    return shifted;
}

MeshMoments MergeMoments(MeshMoments left, MeshMoments right)
{
    float area = left.area + right.area;
    Vec3 middle = 0.5 * (left.center + right.center);
    Vec3 center = area > 0.0 ? (left.center * left.area + right.center * right.area) / area : middle;

    MeshMoments shifted_left = ShiftMoments(left, center);
    MeshMoments shifted_right = ShiftMoments(right, center);

    MeshMoments merged;
    merged.center = center;
    merged.area = area;
    merged.normal = left.normal + right.normal;
    merged.first = shifted_left.first + shifted_right.first;
    for (int axis = 0; axis < 3; ++axis)
        merged.second[axis] = shifted_left.second[axis] + shifted_right.second[axis];
    return merged;
}

struct MomentClimber : BvhClimber {
    static const int moment_words = sizeof(MeshMoments) / sizeof(uint);
    FaceClimber faces;

    MeshMoments MeasureMoments(int position)
    {
        return MeasureFaceMoments(faces.mesh.LoadFace(faces.bvh.primitives[position]));
    }

    MeshMoments LoadMoments(int node)
    {
        return LoadCoherently<MeshMoments, moment_words>(faces.mesh.moments + node);
    }

    void StoreMoments(int node, MeshMoments moments)
    {
        StoreCoherently<MeshMoments, moment_words>(faces.mesh.moments + node, moments);
    }

    MeshMoments MergeItems(int leaf)
    {
        BvhNode node = faces.bvh.nodes[leaf];
        MeshMoments moments = MeasureMoments(node.GetFirstItem());
        for (int position = node.GetFirstItem() + 1; position < node.GetEndItem(); ++position)
            moments = MergeMoments(moments, MeasureMoments(position));
        return moments;
    }

    void WriteLeaf(int leaf)
    {
        faces.WriteLeaf(leaf);
        StoreMoments(leaf, MergeItems(leaf));
    }

    void WriteInner(int index)
    {
        faces.WriteInner(index);
        BvhNode node = faces.bvh.nodes[index];
        MeshMoments left = LoadMoments(node.GetLeft());
        MeshMoments right = LoadMoments(node.GetRight());
        StoreMoments(index, MergeMoments(left, right));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitBoundsAndMoments(uniform MeshData mesh,
                           uniform DevicePointer<float> edge_sums,
                           uint3 thread: SV_DispatchThreadID)
{
    BvhData bvh = mesh.LoadBvh();
    int leaf = int(thread.x);
    if (leaf >= bvh.item_count)
        return;

    MomentClimber climber = {{mesh, bvh, edge_sums}};
    ClimbFromLeaf(bvh, leaf, climber);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitPointFacesAndMoments(uniform MeshData mesh,
                               uniform MeshPointFaces faces,
                               uniform int first_point,
                               uniform int point_count,
                               uniform DevicePointer<float> edge_sums,
                               uint3 thread: SV_DispatchThreadID)
{
    if (int(thread.x) >= point_count)
        return;

    BvhData bvh = mesh.LoadBvh();
    int point = first_point + int(thread.x);
    MomentClimber climber = {{mesh, bvh, edge_sums}};
    for (int slot = faces.offsets[point]; slot < faces.offsets[point + 1]; ++slot)
        ClimbFromMarkedLeaf(bvh, faces.marks, faces.positions[slot], climber);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitChosenFaces(uniform MeshData mesh,
                      uniform ArrayView<Bool> mask,
                      uniform ArrayView<uint> marks,
                      uniform DevicePointer<float> edge_sums,
                      uint3 thread: SV_DispatchThreadID)
{
    BvhData bvh = mesh.LoadBvh();
    int position = int(thread.x);
    if (position >= bvh.item_count || !IsInChosenGroup(bvh, mask, position))
        return;

    FaceClimber climber = {mesh, bvh, edge_sums};
    ClimbFromMarkedLeaf(bvh, marks, position, climber);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitChosenFacesAndMoments(uniform MeshData mesh,
                                uniform ArrayView<Bool> mask,
                                uniform ArrayView<uint> marks,
                                uniform DevicePointer<float> edge_sums,
                                uint3 thread: SV_DispatchThreadID)
{
    BvhData bvh = mesh.LoadBvh();
    int position = int(thread.x);
    if (position >= bvh.item_count || !IsInChosenGroup(bvh, mask, position))
        return;

    MomentClimber climber = {{mesh, bvh, edge_sums}};
    ClimbFromMarkedLeaf(bvh, marks, position, climber);
}

struct BatchedLeaf {
    MeshData mesh;
    BvhData bvh;
    DevicePointer<float> edge_sums;
    int leaf;

    __init(ArrayView<MeshRefitRow> rows, ArrayView<int32_t> first_groups, int group, int thread_in_group)
    {
        int index = FindGroupedRow(first_groups, group);
        MeshRefitRow row = rows[index];
        mesh = *row.mesh;
        bvh = mesh.LoadBvh();
        edge_sums = row.edge_sums;
        leaf = mesh_refit_group_size * (group - first_groups[index]) + thread_in_group;
    }

    bool Exists()
    {
        return leaf < bvh.item_count;
    }
}

[shader("compute")]
[numthreads(mesh_refit_group_size, 1, 1)]
void RefitBatchedFaces(uniform ArrayView<MeshRefitRow> rows,
                       uniform ArrayView<int32_t> first_groups,
                       uniform int groups_per_line,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    int row_group = int(group.y) * groups_per_line + int(group.x);
    BatchedLeaf batched = BatchedLeaf(rows, first_groups, row_group, int(thread));
    if (!batched.Exists())
        return;

    FaceClimber climber = {batched.mesh, batched.bvh, batched.edge_sums};
    ClimbFromLeaf(batched.bvh, batched.leaf, climber);
}

[shader("compute")]
[numthreads(mesh_refit_group_size, 1, 1)]
void RefitBatchedBoundsAndMoments(uniform ArrayView<MeshRefitRow> rows,
                                  uniform ArrayView<int32_t> first_groups,
                                  uniform int groups_per_line,
                                  uint3 group: SV_GroupID,
                                  uint thread: SV_GroupIndex)
{
    int row_group = int(group.y) * groups_per_line + int(group.x);
    BatchedLeaf batched = BatchedLeaf(rows, first_groups, row_group, int(thread));
    if (!batched.Exists())
        return;

    MomentClimber climber = {{batched.mesh, batched.bvh, batched.edge_sums}};
    ClimbFromLeaf(batched.bvh, batched.leaf, climber);
}
