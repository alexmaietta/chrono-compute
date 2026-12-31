// SPDX-License-Identifier: BSD-3-Clause

#include "PointQueryKind.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/mesh/Mesh.slang"

MeshQueryPoint QueryPoint(uint64_t mesh, Vec3 point, float limit, PointQueryKind kind)
{
    switch (kind)
    {
    case PointQueryKind::SignByRays:
        return MeshQueryPoint(mesh, point, limit);
    case PointQueryKind::SignByNormal:
        return MeshQueryPointSignNormal(mesh, point, limit);
    case PointQueryKind::SignByParity:
        return MeshQueryPointSignParity(mesh, point, limit, 3);
    case PointQueryKind::SignByWindingNumber:
        return MeshQueryPointSignWindingNumber(mesh, point, limit);
    case PointQueryKind::FurthestNoSign:
        return MeshQueryFurthestPointNoSign(mesh, point, limit);
    default:
        return MeshQueryPointNoSign(mesh, point, limit);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void QueryPoints(uniform uint64_t mesh,
                 uniform ArrayView<Vec3> points,
                 uniform float limit,
                 uniform PointQueryKind kind,
                 uniform ArrayView<Vec4> found,
                 uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= points.shape[0])
        return;

    MeshQueryPoint query = QueryPoint(mesh, points[row], limit, kind);
    if (!query.result)
    {
        found[row] = Vec4(-1.0, 0.0, query.sign, 0.0);
        return;
    }
    float distance = length(MeshEvalPosition(mesh, query.face, query.u, query.v) - points[row]);
    found[row] = Vec4(float(query.face), distance, query.sign, query.u + query.v);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void MeasureFaces(uniform uint64_t mesh,
                  uniform ArrayView<Vec3> points,
                  uniform ArrayView<Vec3, 2> measures,
                  uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    int face = int(thread.y);
    if (row >= measures.shape[0] || face >= measures.shape[1])
        return;

    MeshFace corners = MeshGet(mesh).LoadFace(face);
    Vec3 point = points[row];
    Vec2 closest = corners.FindClosestWeights(point);
    Vec2 far = corners.FindFurthestWeights(point);
    measures[row, face] = Vec3(length(corners.Interpolate(closest.x, closest.y) - point),
                               length(corners.Interpolate(far.x, far.y) - point),
                               corners.FindSolidAngle(point) / (4.0 * float.getPi()));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindWindingNumbers(uniform uint64_t mesh,
                        uniform ArrayView<Vec3> points,
                        uniform float accuracy,
                        uniform ArrayView<float> windings,
                        uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= points.shape[0])
        return;
    windings[row] = FindWindingNumber(MeshGet(mesh), points[row], accuracy);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CastRays(uniform uint64_t mesh,
              uniform ArrayView<Vec3> starts,
              uniform ArrayView<Vec3> directions,
              uniform float max_t,
              uniform int group,
              uniform ArrayView<Vec4> hits,
              uniform ArrayView<Vec4> normals,
              uniform ArrayView<int2> tallies,
              uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= starts.shape[0])
        return;

    int root = group < 0 ? -1 : MeshGetGroupRoot(mesh, group);
    Vec3 start = starts[row];
    Vec3 direction = directions[row];
    MeshQueryRay hit = MeshQueryRay(mesh, start, direction, max_t, root);
    hits[row] = hit.result ? Vec4(float(hit.face), hit.t, hit.u, hit.v) : Vec4(-1.0);
    normals[row] = Vec4(hit.normal, hit.sign);
    tallies[row] = int2(int(MeshQueryRayAnyhit(mesh, start, direction, max_t, root)),
                        MeshQueryRayCountIntersections(mesh, start, direction, root));
}

struct OddFaces : HitFilter {
    bool Accepts(int face, FaceHit hit)
    {
        return face % 2 == 1;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CastRaysAtOddFaces(uniform uint64_t mesh,
                        uniform ArrayView<Vec3> starts,
                        uniform ArrayView<Vec3> directions,
                        uniform ArrayView<Vec2> hits,
                        uniform ArrayView<int2> tallies,
                        uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= starts.shape[0])
        return;

    Vec3 start = starts[row];
    Vec3 direction = directions[row];
    MeshQueryRay hit = MeshQueryRay(mesh, start, direction, bvh_infinity, OddFaces());
    hits[row] = hit.result ? Vec2(float(hit.face), hit.t) : Vec2(-1.0);
    tallies[row] = int2(int(MeshQueryRayAnyhit(mesh, start, direction, bvh_infinity, OddFaces())),
                        MeshQueryRayCountIntersections(mesh, start, direction, OddFaces()));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CastRaysBeyond(uniform uint64_t mesh,
                    uniform ArrayView<Vec3> starts,
                    uniform ArrayView<Vec3> directions,
                    uniform float min_t,
                    uniform ArrayView<Vec2> hits,
                    uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= starts.shape[0])
        return;

    MeshQueryRay hit = FindClosestHit(MeshGet(mesh), starts[row], directions[row], min_t, bvh_infinity, -1);
    hits[row] = hit.result ? Vec2(float(hit.face), hit.t) : Vec2(-1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void IntersectFaces(uniform uint64_t mesh,
                    uniform ArrayView<Vec3> starts,
                    uniform ArrayView<Vec3> directions,
                    uniform ArrayView<float, 2> distances,
                    uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    int face = int(thread.y);
    if (row >= distances.shape[0] || face >= distances.shape[1])
        return;

    FaceHit hit;
    bool is_hit = WatertightRay(starts[row], directions[row]).Intersect(MeshGet(mesh).LoadFace(face), hit);
    distances[row, face] = is_hit && hit.t >= 0.0 ? hit.t : -1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void QueryVolumes(uniform uint64_t mesh,
                  uniform ArrayView<Vec3> centers,
                  uniform float half_size,
                  uniform ArrayView<int, 2> box_hits,
                  uniform ArrayView<int, 2> sphere_hits,
                  uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= centers.shape[0])
        return;

    int face;
    Vec3 center = centers[row];
    MeshQuery<BvhAabb> boxes = MeshQueryAabb(mesh, center - half_size, center + half_size);
    while (MeshQueryAabbNext(boxes, face))
        box_hits[row, face] = box_hits[row, face] + 1;

    MeshQuery<BvhSphere> spheres = MeshQuerySphere(mesh, center, half_size);
    while (MeshQueryNext(spheres, face))
        sphere_hits[row, face] = sphere_hits[row, face] + 1;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void EvaluateFace(uniform uint64_t mesh,
                  uniform int face,
                  uniform Vec2 weights,
                  uniform ArrayView<Vec3> values,
                  uniform ArrayView<int> corners)
{
    values[0] = MeshEvalPosition(mesh, face, weights.x, weights.y);
    values[1] = MeshEvalVelocity(mesh, face, weights.x, weights.y);
    values[2] = MeshEvalFaceNormal(mesh, face);
    values[3] = MeshGetPoint(mesh, MeshGetIndex(mesh, 3 * face));
    values[4] = MeshGetVelocity(mesh, MeshGetIndex(mesh, 3 * face));
    corners[0] = MeshGetIndex(mesh, 3 * face + 1);
    corners[1] = int(MeshGetBvh(mesh) != 0);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadVelocity(uniform uint64_t mesh, uniform int point, uniform ArrayView<Vec3> velocity)
{
    velocity[0] = MeshGetVelocity(mesh, point);
}
