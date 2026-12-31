// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/heightfield/HeightfieldCursor.slang"
#include "chrono_compute/spatial/mesh/Mesh.slang"

namespace chrono_compute {

[Differentiable]
Vec3 HeightfieldGetPoint(uint64_t id, int grid, int row, int column)
{
    HeightfieldGrid heightfield = HeightfieldGetGrid(id, grid);
    int2 post = int2(column, row);
    return Vec3(no_diff heightfield.LocatePost(post), heightfield.LoadHeight(post));
}

[Differentiable]
float HeightfieldEvalHeight(uint64_t id, int grid, Vec2 position)
{
    return HeightfieldGetGrid(id, grid).EvalHeight(position);
}

[Differentiable]
Vec3 HeightfieldEvalPosition(uint64_t id, int grid, int face, float bary_u, float bary_v)
{
    return HeightfieldGetGrid(id, grid).LoadFace(face).Interpolate(bary_u, bary_v);
}

[Differentiable]
Vec3 HeightfieldEvalFaceNormal(uint64_t id, int grid, int face)
{
    return normalize(HeightfieldGetGrid(id, grid).LoadFace(face).FindAreaNormal());
}

struct HeightfieldRay : HeightfieldVolume {
    BvhRay bounds;
    int2 first_child;
    float reach;

    __init(Vec3 start, Vec3 direction, float reach)
    {
        this.bounds = BvhRay(start, direction);
        this.first_child = select(direction.xy < 0.0, int2(1), int2(0));
        this.reach = reach;
    }

    int2 ChooseFirstChild(Vec2 center)
    {
        return first_child;
    }

    bool Reaches(Vec3 lower, Vec3 upper)
    {
        return bounds.Overlaps(lower, upper, reach);
    }
}

MeshQueryRay FindClosestHit(HeightfieldGrid grid, Vec3 start, Vec3 dir, float min_t, float max_t)
{
    MeshQueryRay closest = MeshQueryRay();
    WatertightRay ray = WatertightRay(start, dir);
    HeightfieldRay volume = HeightfieldRay(start, dir, max_t);
    HeightfieldCursor cursor = HeightfieldCursor(grid);

    HeightfieldCell cell;
    while (cursor.FindNextCell(grid, volume, cell))
    {
        for (int half = 0; half < heightfield_cell_face_count; ++half)
        {
            int face = cell.first_face + half;
            MeshFace corners = cell.GetFace(half);
            FaceHit hit;
            bool is_reached = ray.Intersect(corners, hit) && hit.t < volume.reach && hit.t >= min_t;
            bool is_nearer = is_reached && (!closest.result || hit.t < closest.t || face < closest.face);
            if (!is_nearer)
                continue;

            volume.reach = NextUp(hit.t);
            closest.Record(face, hit, corners);
        }
    }

    if (closest.result)
        closest.normal = normalize(closest.normal);
    return closest;
}

bool FindAnyHit(HeightfieldGrid grid, Vec3 start, Vec3 dir, float min_t, float max_t)
{
    WatertightRay ray = WatertightRay(start, dir);
    HeightfieldRay volume = HeightfieldRay(start, dir, max_t);
    HeightfieldCursor cursor = HeightfieldCursor(grid);

    HeightfieldCell cell;
    while (cursor.FindNextCell(grid, volume, cell))
    {
        for (int half = 0; half < heightfield_cell_face_count; ++half)
        {
            FaceHit hit;
            if (ray.Intersect(cell.GetFace(half), hit) && hit.t < max_t && hit.t >= min_t)
                return true;
        }
    }
    return false;
}

[Differentiable]
MeshQueryRay HeightfieldQueryRay(uint64_t id, int grid, Vec3 start, Vec3 dir, no_diff float max_t)
{
    HeightfieldGrid heightfield = HeightfieldGetGrid(id, grid);
    MeshQueryRay found = no_diff FindClosestHit(heightfield, start, dir, 0.0, max_t);
    return TrackHit(found, heightfield, start, dir);
}

bool HeightfieldQueryRayAnyhit(uint64_t id, int grid, Vec3 start, Vec3 dir, float max_t)
{
    return FindAnyHit(HeightfieldGetGrid(id, grid), start, dir, 0.0, max_t);
}

struct HeightfieldPoint : HeightfieldVolume {
    ClosestFaceSearch search;

    int2 ChooseFirstChild(Vec2 center)
    {
        return select(search.point.xy > center, int2(1), int2(0));
    }

    bool Reaches(Vec3 lower, Vec3 upper)
    {
        return search.Reaches(search.RankNode(lower, upper));
    }
}

MeshQueryPoint FindClosestFace(HeightfieldGrid heightfield, Vec3 point, float max_dist)
{
    HeightfieldPoint volume = {ClosestFaceSearch(point, max_dist)};
    HeightfieldCursor cursor = HeightfieldCursor(heightfield);

    HeightfieldCell cell;
    while (cursor.FindNextCell(heightfield, volume, cell))
    {
        for (int half = 0; half < heightfield_cell_face_count; ++half)
            volume.search.Consider(cell.first_face + half, cell.GetFace(half));
    }

    MeshQueryPoint closest = DescribeFacePoint(volume.search.face, volume.search.weights);
    if (closest.result)
        closest.sign = point.z < heightfield.EvalHeight(point.xy) ? -1.0 : 1.0;
    return closest;
}

[Differentiable]
MeshQueryPoint HeightfieldQueryPoint(uint64_t id, int grid, Vec3 point, no_diff float max_dist)
{
    HeightfieldGrid heightfield = HeightfieldGetGrid(id, grid);
    MeshQueryPoint found = no_diff FindClosestFace(heightfield, point, max_dist);
    return TrackClosestPoint(found, heightfield, point);
}

struct HeightfieldOverlap<Volume : MeshVolume> : HeightfieldVolume {
    Volume volume;

    int2 ChooseFirstChild(Vec2 center)
    {
        return int2(0);
    }

    bool Reaches(Vec3 lower, Vec3 upper)
    {
        return volume.Overlaps(lower, upper, bvh_infinity);
    }
}

struct HeightfieldQuery<Volume : MeshVolume> {
    HeightfieldGrid grid;
    HeightfieldOverlap<Volume> overlap;
    HeightfieldCursor cursor;
    HeightfieldCell cell;
    int next_half;

    __init(HeightfieldGrid grid, Volume volume)
    {
        this.grid = grid;
        this.overlap = {volume};
        this.cursor = HeightfieldCursor(grid);
        this.cell = {};
        this.next_half = heightfield_cell_face_count;
    }

    [mutating] bool FindNext(out int index)
    {
        index = -1;
        while (FindNextCandidate())
        {
            int half = next_half++;
            if (!overlap.volume.OverlapsFace(cell.GetFace(half)))
                continue;

            index = cell.first_face + half;
            return true;
        }
        return false;
    }

    [mutating] bool FindNextCandidate()
    {
        if (next_half < heightfield_cell_face_count)
            return true;

        next_half = 0;
        return cursor.FindNextCell(grid, overlap, cell);
    }
}

HeightfieldQuery<BvhAabb> HeightfieldQueryAabb(uint64_t id, int grid, Vec3 low, Vec3 high)
{
    BvhAabb box = {low, high};
    return HeightfieldQuery<BvhAabb>(HeightfieldGetGrid(id, grid), box);
}

HeightfieldQuery<BvhSphere> HeightfieldQuerySphere(uint64_t id, int grid, Vec3 center, float radius)
{
    BvhSphere sphere = {center, max(radius, 0.0)};
    return HeightfieldQuery<BvhSphere>(HeightfieldGetGrid(id, grid), sphere);
}

bool HeightfieldQueryNext<Volume : MeshVolume>(inout HeightfieldQuery<Volume> query, out int index)
{
    return query.FindNext(index);
}

}  // namespace chrono_compute
