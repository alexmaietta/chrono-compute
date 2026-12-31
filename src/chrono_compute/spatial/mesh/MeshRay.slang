// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/bvh/Bvh.slang"
#include "chrono_compute/spatial/mesh/MeshFace.slang"

namespace chrono_compute {

struct FaceHit {
    float t;
    float u;
    float v;
    float det;
}

interface HitFilter {
    bool Accepts(int face, FaceHit hit);
}

struct AcceptEveryHit : HitFilter {
    bool Accepts(int face, FaceHit hit)
    {
        return true;
    }
}

struct WatertightRay {
    Vec3 start;
    int3 axes;
    Vec3 shear;

    __init(Vec3 start, Vec3 direction)
    {
        Vec3 extent = abs(direction);
        int kz = extent.y > extent.x ? 1 : 0;
        kz = extent.z > extent[kz] ? 2 : kz;
        int kx = (kz + 1) % 3;
        int ky = (kx + 1) % 3;
        bool flips_winding = direction[kz] < 0.0;

        this.start = start;
        this.axes = flips_winding ? int3(ky, kx, kz) : int3(kx, ky, kz);
        this.shear = Vec3(direction[axes.x] / direction[kz], direction[axes.y] / direction[kz],
                          1.0 / direction[kz]);
    }

    Vec2 Project(Vec3 corner)
    {
        return Vec2(corner[axes.x] - shear.x * corner[axes.z],
                    corner[axes.y] - shear.y * corner[axes.z]);
    }

    bool Intersect(MeshFace face, out FaceHit hit)
    {
        hit = {};
        Vec3 to_a = face.a - start;
        Vec3 to_b = face.b - start;
        Vec3 to_c = face.c - start;
        Vec2 a = Project(to_a);
        Vec2 b = Project(to_b);
        Vec2 c = Project(to_c);

        float weight_a = SubtractProducts(c.x, b.y, c.y, b.x);
        float weight_b = SubtractProducts(a.x, c.y, a.y, c.x);
        float weight_c = SubtractProducts(b.x, a.y, b.y, a.x);
        bool has_negative = weight_a < 0.0 || weight_b < 0.0 || weight_c < 0.0;
        bool has_positive = weight_a > 0.0 || weight_b > 0.0 || weight_c > 0.0;
        float det = weight_a + weight_b + weight_c;
        if ((has_negative && has_positive) || det == 0.0)
            return false;

        float scaled_t = shear.z * (weight_a * to_a[axes.z] + weight_b * to_b[axes.z] +
                                    weight_c * to_c[axes.z]);
        uint det_sign = asuint(det) & 0x80000000u;
        bool is_behind = asfloat(asuint(scaled_t) ^ det_sign) < 0.0;
        if (is_behind)
            return false;

        float inverse_det = 1.0 / det;
        hit.t = scaled_t * inverse_det;
        hit.u = weight_a * inverse_det;
        hit.v = weight_b * inverse_det;
        hit.det = det;
        return true;
    }
}

struct MeshQueryRay : IDifferentiable {
    bool result;
    float sign;
    int face;
    float t;
    float u;
    float v;
    Vec3 normal;

    __init()
    {
        result = false;
        sign = 0.0;
        face = 0;
        t = 0.0;
        u = 0.0;
        v = 0.0;
        normal = Vec3(0.0);
    }

    [Differentiable] __init(uint64_t id, Vec3 start, Vec3 dir, no_diff float max_t, int root = -1)
    {
        MeshQueryRay found = no_diff FindClosestHit(MeshGet(id), start, dir, 0.0, max_t, root);
        this = TrackHit(found, MeshGet(id), start, dir);
    }

    [Differentiable] __init<Filter : HitFilter>(uint64_t id,
                                                Vec3 start,
                                                Vec3 dir,
                                                no_diff float max_t,
                                                no_diff Filter filter,
                                                int root = -1)
    {
        MeshQueryRay found = no_diff FindClosestHit(MeshGet(id), start, dir, 0.0, max_t, root, filter);
        this = TrackHit(found, MeshGet(id), start, dir);
    }

    [mutating] void Record(int face, FaceHit hit, MeshFace corners)
    {
        this.result = true;
        this.sign = hit.det;
        this.face = face;
        this.t = hit.t;
        this.u = hit.u;
        this.v = hit.v;
        this.normal = corners.FindAreaNormal();
    }
}

[Differentiable]
MeshQueryRay RefineFaceHit<Faces : FaceSource>(no_diff MeshQueryRay found, no_diff Faces faces, Vec3 start, Vec3 dir)
{
    MeshFace corners = faces.LoadFace(found.face);
    Vec3 area_normal = corners.FindAreaNormal();
    float t = dot(area_normal, corners.a - start) / dot(area_normal, dir);
    Vec2 weights = corners.FindWeights(start + t * dir);

    MeshQueryRay hit = found;
    hit.t = t;
    hit.u = weights.x;
    hit.v = weights.y;
    hit.normal = normalize(area_normal);
    return hit;
}

[BackwardDerivative(TrackHitBackward)]
MeshQueryRay TrackHit<Faces : FaceSource>(no_diff MeshQueryRay found, no_diff Faces faces, Vec3 start, Vec3 dir)
{
    return found;
}

void TrackHitBackward<Faces : FaceSource>(MeshQueryRay found,
                                          Faces faces,
                                          inout DifferentialPair<Vec3> start,
                                          inout DifferentialPair<Vec3> dir,
                                          MeshQueryRay.Differential slope)
{
    if (found.result)
    {
        bwd_diff(RefineFaceHit<Faces>)(found, faces, start, dir, slope);
        return;
    }
    start = diffPair(start.p, Vec3.dzero());
    dir = diffPair(dir.p, Vec3.dzero());
}

MeshQueryRay FindClosestHit<Filter : HitFilter>(MeshData mesh,
                                                Vec3 start,
                                                Vec3 dir,
                                                float min_t,
                                                float max_t,
                                                int root,
                                                Filter filter)
{
    MeshQueryRay closest = MeshQueryRay();
    BvhData bvh = mesh.LoadBvh();
    if (bvh.item_count == 0)
        return closest;

    WatertightRay ray = WatertightRay(start, dir);
    BvhStack stack;
    BvhRayCursor cursor = BvhRayCursor(bvh, BvhRay(start, dir), root);
    float reach = max_t;
    bool has_node = true;
    while (has_node)
    {
        BvhNode node = bvh.LoadNode(cursor.node);
        if (!node.IsLeaf())
        {
            has_node = cursor.Descend(node, reach, stack);
            continue;
        }

        for (int position = node.GetFirstItem(); position < node.GetEndItem(); ++position)
        {
            int face = bvh.primitives[position];
            MeshFace corners = mesh.LoadFace(face);
            FaceHit hit;
            bool is_reached = ray.Intersect(corners, hit) && hit.t < reach && hit.t >= min_t;
            bool is_nearer = is_reached && (!closest.result || hit.t < closest.t || face < closest.face);
            if (!is_nearer || !filter.Accepts(face, hit))
                continue;

            reach = NextUp(hit.t);
            closest.Record(face, hit, corners);
        }
        has_node = cursor.Pop(stack);
    }

    if (closest.result)
        closest.normal = normalize(closest.normal);
    return closest;
}

MeshQueryRay FindClosestHit(MeshData mesh, Vec3 start, Vec3 dir, float min_t, float max_t, int root)
{
    return FindClosestHit(mesh, start, dir, min_t, max_t, root, AcceptEveryHit());
}

bool FindAnyHit<Filter : HitFilter>(MeshData mesh,
                                    Vec3 start,
                                    Vec3 dir,
                                    float min_t,
                                    float max_t,
                                    int root,
                                    Filter filter)
{
    WatertightRay ray = WatertightRay(start, dir);
    BvhQuery<BvhRay> query = BvhQueryRay(mesh.bvh, start, dir, root);

    int face;
    while (query.FindNextCandidate(face, max_t))
    {
        FaceHit hit;
        bool is_reached = ray.Intersect(mesh.LoadFace(face), hit) && hit.t < max_t && hit.t >= min_t;
        if (is_reached && filter.Accepts(face, hit))
            return true;
    }
    return false;
}

bool FindAnyHit(MeshData mesh, Vec3 start, Vec3 dir, float min_t, float max_t, int root)
{
    return FindAnyHit(mesh, start, dir, min_t, max_t, root, AcceptEveryHit());
}

bool MeshQueryRayAnyhit(uint64_t id, Vec3 start, Vec3 dir, float max_t, int root = -1)
{
    return FindAnyHit(MeshGet(id), start, dir, 0.0, max_t, root);
}

bool MeshQueryRayAnyhit<Filter : HitFilter>(uint64_t id, Vec3 start, Vec3 dir, float max_t, Filter filter, int root = -1)
{
    return FindAnyHit(MeshGet(id), start, dir, 0.0, max_t, root, filter);
}

int CountCrossings<Filter : HitFilter>(MeshData mesh, Vec3 start, Vec3 dir, int root, Filter filter)
{
    WatertightRay ray = WatertightRay(start, dir);
    BvhQuery<BvhRay> query = BvhQueryRay(mesh.bvh, start, dir, root);

    int count = 0;
    int face;
    while (query.FindNextCandidate(face, bvh_infinity))
    {
        FaceHit hit;
        bool is_reached = ray.Intersect(mesh.LoadFace(face), hit) && hit.t >= 0.0;
        if (is_reached && filter.Accepts(face, hit))
            ++count;
    }
    return count;
}

int CountCrossings(MeshData mesh, Vec3 start, Vec3 dir, int root)
{
    return CountCrossings(mesh, start, dir, root, AcceptEveryHit());
}

int MeshQueryRayCountIntersections(uint64_t id, Vec3 start, Vec3 dir, int root = -1)
{
    return CountCrossings(MeshGet(id), start, dir, root);
}

int MeshQueryRayCountIntersections<Filter : HitFilter>(uint64_t id, Vec3 start, Vec3 dir, Filter filter, int root = -1)
{
    return CountCrossings(MeshGet(id), start, dir, root, filter);
}

}  // namespace chrono_compute
