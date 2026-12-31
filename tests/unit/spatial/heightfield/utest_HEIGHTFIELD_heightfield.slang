// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/heightfield/Heightfield.slang"
#include "chrono_compute/spatial/mesh/Mesh.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void ReadPoints(uniform uint64_t heightfield,
                uniform int grid,
                uniform int first_post,
                uniform ArrayView<Vec3, 2> points,
                uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.y);
    int column = int(thread.x);
    if (row < points.shape[0] && column < points.shape[1])
        points[row, column] = HeightfieldGetPoint(heightfield, grid, first_post + row, first_post + column);
}

Vec4 DescribeHit(MeshQueryRay hit)
{
    return hit.result ? Vec4(float(hit.face), hit.t, hit.u, hit.v) : Vec4(-1.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CastRays(uniform uint64_t heightfield,
              uniform int grid,
              uniform ArrayView<Vec3> starts,
              uniform ArrayView<Vec3> directions,
              uniform float max_t,
              uniform ArrayView<Vec4> hits,
              uniform ArrayView<Vec4> normals,
              uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= Length(starts))
        return;

    MeshQueryRay hit = HeightfieldQueryRay(heightfield, grid, starts[row], directions[row], max_t);
    bool is_blocked = HeightfieldQueryRayAnyhit(heightfield, grid, starts[row], directions[row], max_t);
    hits[row] = DescribeHit(hit);
    normals[row] = Vec4(hit.normal, float(is_blocked));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CastMeshRays(uniform uint64_t mesh,
                  uniform ArrayView<Vec3> starts,
                  uniform ArrayView<Vec3> directions,
                  uniform float max_t,
                  uniform ArrayView<Vec4> hits,
                  uniform ArrayView<Vec4> normals,
                  uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= Length(starts))
        return;

    MeshQueryRay hit = MeshQueryRay(mesh, starts[row], directions[row], max_t);
    hits[row] = DescribeHit(hit);
    normals[row] = Vec4(hit.normal, float(hit.result));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CastRaysBeyond(uniform uint64_t heightfield,
                    uniform Vec3 start,
                    uniform Vec3 direction,
                    uniform ArrayView<float> min_distances,
                    uniform ArrayView<Vec2> hits,
                    uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= Length(min_distances))
        return;

    HeightfieldGrid grid = HeightfieldGetGrid(heightfield, 0);
    MeshQueryRay hit = FindClosestHit(grid, start, direction, min_distances[row], bvh_infinity);
    bool is_blocked = FindAnyHit(grid, start, direction, min_distances[row], bvh_infinity);
    hits[row] = Vec2(hit.result ? hit.t : -1.0, float(is_blocked));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void QueryPoints(uniform uint64_t heightfield,
                 uniform int grid,
                 uniform uint64_t mesh,
                 uniform ArrayView<Vec3> points,
                 uniform float limit,
                 uniform ArrayView<Vec4> found,
                 uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= Length(points))
        return;

    Vec3 point = points[row];
    MeshQueryPoint closest = HeightfieldQueryPoint(heightfield, grid, point, limit);
    MeshQueryPoint expected = MeshQueryPointNoSign(mesh, point, limit);
    Vec3 position = HeightfieldEvalPosition(heightfield, grid, closest.face, closest.u, closest.v);
    Vec3 expected_position = MeshEvalPosition(mesh, expected.face, expected.u, expected.v);
    found[row] = Vec4(closest.result ? length(position - point) : -1.0,
                      expected.result ? length(expected_position - point) : -1.0,
                      closest.sign,
                      HeightfieldEvalHeight(heightfield, grid, point.xy));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void QueryVolumes(uniform uint64_t heightfield,
                  uniform int grid,
                  uniform uint64_t mesh,
                  uniform ArrayView<Vec3> centers,
                  uniform float half_size,
                  uniform ArrayView<Vec2i, 2> box_hits,
                  uniform ArrayView<Vec2i, 2> sphere_hits,
                  uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= Length(centers))
        return;

    int face;
    Vec3 center = centers[row];
    Vec3 low = center - half_size;
    Vec3 high = center + half_size;
    HeightfieldQuery<BvhAabb> boxes = HeightfieldQueryAabb(heightfield, grid, low, high);
    while (HeightfieldQueryNext(boxes, face))
        box_hits[row, face] = box_hits[row, face] + int2(1, 0);
    MeshQuery<BvhAabb> mesh_boxes = MeshQueryAabb(mesh, low, high);
    while (MeshQueryNext(mesh_boxes, face))
        box_hits[row, face] = box_hits[row, face] + int2(0, 1);

    HeightfieldQuery<BvhSphere> spheres = HeightfieldQuerySphere(heightfield, grid, center, half_size);
    while (HeightfieldQueryNext(spheres, face))
        sphere_hits[row, face] = sphere_hits[row, face] + int2(1, 0);
    MeshQuery<BvhSphere> mesh_spheres = MeshQuerySphere(mesh, center, half_size);
    while (MeshQueryNext(mesh_spheres, face))
        sphere_hits[row, face] = sphere_hits[row, face] + int2(0, 1);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateFaceNormals(uniform uint64_t heightfield, uniform ArrayView<Vec3> normals)
{
    normals[0] = HeightfieldEvalFaceNormal(heightfield, 0, 0);
    normals[1] = HeightfieldEvalFaceNormal(heightfield, 0, 1);
}
