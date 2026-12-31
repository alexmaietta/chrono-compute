// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/heightfield/Heightfield.slang"
#include "support/CameraRays.slang"

interface Terrain {
    __init(uint64_t id);
    MeshQueryRay FindClosestHit(Vec3 start, Vec3 direction);
    bool FindAnyHit(Vec3 start, Vec3 direction);
    int FindClosestFace(Vec3 point);
    int CountFacesInBox(Vec3 low, Vec3 high);
}

struct HeightfieldTerrain : Terrain {
    static const int grid = 0;
    uint64_t id;

    __init(uint64_t id)
    {
        this.id = id;
    }

    MeshQueryRay FindClosestHit(Vec3 start, Vec3 direction)
    {
        return HeightfieldQueryRay(id, grid, start, direction, camera_reach);
    }

    bool FindAnyHit(Vec3 start, Vec3 direction)
    {
        return HeightfieldQueryRayAnyhit(id, grid, start, direction, camera_reach);
    }

    int FindClosestFace(Vec3 point)
    {
        return HeightfieldQueryPoint(id, grid, point, camera_reach).face;
    }

    int CountFacesInBox(Vec3 low, Vec3 high)
    {
        HeightfieldQuery<BvhAabb> query = HeightfieldQueryAabb(id, grid, low, high);
        int count = 0;
        int face;
        while (HeightfieldQueryNext(query, face))
            ++count;
        return count;
    }
}

struct MeshTerrain : Terrain {
    uint64_t id;

    __init(uint64_t id)
    {
        this.id = id;
    }

    MeshQueryRay FindClosestHit(Vec3 start, Vec3 direction)
    {
        return MeshQueryRay(id, start, direction, camera_reach);
    }

    bool FindAnyHit(Vec3 start, Vec3 direction)
    {
        return MeshQueryRayAnyhit(id, start, direction, camera_reach);
    }

    int FindClosestFace(Vec3 point)
    {
        return MeshQueryPointNoSign(id, point, camera_reach).face;
    }

    int CountFacesInBox(Vec3 low, Vec3 high)
    {
        MeshQuery<BvhAabb> query = MeshQueryAabb(id, low, high);
        int count = 0;
        int face;
        while (MeshQueryNext(query, face))
            ++count;
        return count;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindClosestHits<Ground : Terrain>(uniform uint64_t terrain,
                                       uniform int width,
                                       uniform Vec3 slant,
                                       uniform ArrayView<float> depths,
                                       uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel >= Length(depths))
        return;

    Vec3 direction = FindCameraDirection(pixel, width) + slant;
    MeshQueryRay hit = Ground(terrain).FindClosestHit(camera_eye - 2.0 * slant, direction);
    depths[pixel] = hit.result ? hit.t : -1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindAnyHits<Ground : Terrain>(uniform uint64_t terrain,
                                   uniform int width,
                                   uniform Vec3 slant,
                                   uniform ArrayView<int> blocked,
                                   uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel >= Length(blocked))
        return;

    Vec3 direction = FindCameraDirection(pixel, width) + slant;
    blocked[pixel] = int(Ground(terrain).FindAnyHit(camera_eye - 2.0 * slant, direction));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindClosestPoints<Ground : Terrain>(uniform uint64_t terrain,
                                         uniform ArrayView<Vec3> probes,
                                         uniform ArrayView<int> faces,
                                         uint3 thread: SV_DispatchThreadID)
{
    int probe = int(thread.x);
    if (probe < Length(faces))
        faces[probe] = Ground(terrain).FindClosestFace(probes[probe]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CountFacesInBoxes<Ground : Terrain>(uniform uint64_t terrain,
                                         uniform ArrayView<Vec3> probes,
                                         uniform float half_size,
                                         uniform ArrayView<int> counts,
                                         uint3 thread: SV_DispatchThreadID)
{
    int probe = int(thread.x);
    if (probe < Length(counts))
        counts[probe] = Ground(terrain).CountFacesInBox(probes[probe] - half_size, probes[probe] + half_size);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void EvaluateHeights(uniform uint64_t heightfield,
                     uniform ArrayView<Vec3> probes,
                     uniform ArrayView<float> heights,
                     uint3 thread: SV_DispatchThreadID)
{
    int probe = int(thread.x);
    if (probe < Length(heights))
        heights[probe] = HeightfieldEvalHeight(heightfield, 0, probes[probe].xy);
}
