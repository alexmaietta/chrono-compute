// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/mesh/MeshPoint.slang"

namespace chrono_compute {

uint64_t MeshGetBvh(uint64_t id)
{
    return MeshGet(id).bvh;
}

int MeshGetGroupRoot(uint64_t id, int group)
{
    return BvhGetGroupRoot(MeshGetBvh(id), group);
}

[Differentiable]
Vec3 MeshGetPoint(uint64_t id, int index)
{
    return MeshGet(id).points[index];
}

[Differentiable]
Vec3 MeshGetVelocity(uint64_t id, int index)
{
    return MeshGet(id).velocities[index];
}

int MeshGetIndex(uint64_t id, int index)
{
    return MeshGet(id).indices[index];
}

[Differentiable]
Vec3 MeshEvalPosition(uint64_t id, int face, float bary_u, float bary_v)
{
    return MeshGet(id).LoadFace(face).Interpolate(bary_u, bary_v);
}

[Differentiable]
Vec3 MeshEvalVelocity(uint64_t id, int face, float bary_u, float bary_v)
{
    MeshData mesh = MeshGet(id);
    return mesh.LoadCorners(mesh.velocities, face).Interpolate(bary_u, bary_v);
}

[Differentiable]
Vec3 MeshEvalFaceNormal(uint64_t id, int face)
{
    return normalize(MeshGet(id).LoadFace(face).FindAreaNormal());
}

interface MeshVolume : BvhVolume {
    bool OverlapsFace(MeshFace face);
}

extension BvhAabb : MeshVolume {
    bool OverlapsFace(MeshFace face)
    {
        return Overlaps(face.FindLower(), face.FindUpper(), bvh_infinity);
    }
}

extension BvhSphere : MeshVolume {
    bool OverlapsFace(MeshFace face)
    {
        Vec3 offset = face.FindClosestPoint(center) - center;
        return dot(offset, offset) <= radius * radius;
    }
}

struct MeshQuery<Volume : MeshVolume> {
    MeshData mesh;
    BvhQuery<Volume> faces;

    [mutating] bool FindNext(out int index)
    {
        while (faces.FindNextCandidate(index, bvh_infinity))
        {
            if (faces.volume.OverlapsFace(mesh.LoadFace(index)))
                return true;
        }
        return false;
    }
}

MeshQuery<BvhAabb> MeshQueryAabb(uint64_t id, Vec3 low, Vec3 high)
{
    MeshData mesh = MeshGet(id);
    return {mesh, BvhQueryAabb(mesh.bvh, low, high)};
}

MeshQuery<BvhSphere> MeshQuerySphere(uint64_t id, Vec3 center, float radius)
{
    MeshData mesh = MeshGet(id);
    return {mesh, BvhQuerySphere(mesh.bvh, center, radius)};
}

bool MeshQueryNext<Volume : MeshVolume>(inout MeshQuery<Volume> query, out int index)
{
    return query.FindNext(index);
}

bool MeshQueryAabbNext<Volume : MeshVolume>(inout MeshQuery<Volume> query, out int index)
{
    return query.FindNext(index);
}

}  // namespace chrono_compute
