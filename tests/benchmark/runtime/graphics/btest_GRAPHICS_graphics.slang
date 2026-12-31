// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/AccelerationStructures.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "support/CameraRays.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void TraceStructure(uniform uint64_t structure,
                    uniform int width,
                    uniform ArrayView<float> depths,
                    uint3 thread: SV_DispatchThreadID)
{
    static const uint visible_to_every_ray = 0xFFu;
    int pixel = int(thread.x);
    if (pixel >= Length(depths))
        return;

    RayDesc ray;
    ray.Origin = camera_eye;
    ray.Direction = FindCameraDirection(pixel, width);
    ray.TMin = 0.0;
    ray.TMax = camera_reach;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    RaytracingAccelerationStructure scene = FindAccelerationStructure(structure);
    query.TraceRayInline(scene, RAY_FLAG_NONE, visible_to_every_ray, ray);
    while (query.Proceed())
    {
    }

    bool is_hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    depths[pixel] = is_hit ? query.CommittedRayT() : -1.0;
}
