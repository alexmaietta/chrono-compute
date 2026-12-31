// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/AccelerationStructures.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void TraceDown(uniform uint64_t structure,
               uniform Vec3 origin,
               uniform uint ray_flags,
               uniform ArrayView<Vec4> hits)
{
    static const uint visible_to_every_ray = 0xFFu;
    static const float reach = 100.0;
    static const float box_distance = 1.0;

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = Vec3(0.0, 0.0, -1.0);
    ray.TMin = 0.0;
    ray.TMax = reach;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(FindAccelerationStructure(structure), ray_flags, visible_to_every_ray, ray);
    while (query.Proceed())
    {
        bool is_box = query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE;
        if (is_box)
            query.CommitProceduralPrimitiveHit(box_distance);
    }

    bool is_hit = query.CommittedStatus() != COMMITTED_NOTHING;
    hits[0] = is_hit ? Vec4(query.CommittedRayT(), float(query.CommittedInstanceIndex()),
                            float(query.CommittedInstanceID()), float(query.CommittedPrimitiveIndex()))
                     : Vec4(-1.0);
}
