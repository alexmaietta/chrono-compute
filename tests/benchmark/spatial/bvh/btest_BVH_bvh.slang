// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/Bvh.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void FindNearestBoxes(uniform uint64_t bvh,
                      uniform ArrayView<Vec3> origins,
                      uniform ArrayView<Vec3> directions,
                      uniform ArrayView<int> nearest,
                      uint3 thread: SV_DispatchThreadID)
{
    int ray = int(thread.x);
    if (ray >= Length(nearest))
        return;

    BvhQuery<BvhRay> query = BvhQueryRay(bvh, origins[ray], directions[ray]);
    float reach = bvh_infinity;
    int found = -1;
    int item;
    while (BvhQueryNext(query, item, reach))
    {
        float entry;
        Vec3 lower = query.bvh.lowers[item];
        Vec3 upper = query.bvh.uppers[item];
        bool is_nearer = query.volume.Intersects(lower, upper, entry) && entry < reach;
        if (!is_nearer)
            continue;

        reach = entry;
        found = item;
    }
    nearest[ray] = found;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CountOverlaps(uniform uint64_t bvh,
                   uniform ArrayView<Vec3> lowers,
                   uniform ArrayView<Vec3> uppers,
                   uniform ArrayView<int> counts,
                   uint3 thread: SV_DispatchThreadID)
{
    int box = int(thread.x);
    if (box >= Length(counts))
        return;

    BvhQuery<BvhAabb> query = BvhQueryAabb(bvh, lowers[box], uppers[box]);
    int count = 0;
    int item;
    while (BvhQueryNext(query, item))
        ++count;
    counts[box] = count;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CountWorldOverlaps(uniform uint64_t bvh,
                        uniform ArrayView<int> group_roots,
                        uniform ArrayView<int> groups,
                        uniform ArrayView<int> counts,
                        uint3 thread: SV_DispatchThreadID)
{
    int box = int(thread.x);
    if (box >= Length(counts))
        return;

    BvhData data = *Ptr<BvhData>(bvh);
    BvhQuery<BvhAabb> query =
        BvhQueryAabb(bvh, data.lowers[box], data.uppers[box], group_roots[groups[box]]);
    int count = 0;
    int item;
    while (BvhQueryNext(query, item))
        ++count;
    counts[box] = count;
}
