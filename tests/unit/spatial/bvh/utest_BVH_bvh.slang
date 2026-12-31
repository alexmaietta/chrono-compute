// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/Bvh.slang"

void CountHits<Volume : BvhVolume>(BvhQuery<Volume> query,
                                   float max_dist,
                                   ArrayView<int, 2> hits,
                                   int row)
{
    int item;
    while (BvhQueryNext(query, item, max_dist))
        hits[row, item] = hits[row, item] + 1;
}

[shader("compute")]
[numthreads(16, 1, 1)]
void QueryAabbs(uniform uint64_t bvh,
                uniform ArrayView<Vec3> lowers,
                uniform ArrayView<Vec3> uppers,
                uniform ArrayView<int> groups,
                uniform ArrayView<int, 2> hits,
                uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= hits.shape[0])
        return;

    int root = -1;
    if (groups.shape[0] > 0)
    {
        root = BvhGetGroupRoot(bvh, groups[row]);
        if (root < 0)
            return;
    }
    CountHits(BvhQueryAabb(bvh, lowers[row], uppers[row], root), bvh_infinity, hits, row);
}

[shader("compute")]
[numthreads(16, 1, 1)]
void ListVisits(uniform uint64_t bvh,
                uniform ArrayView<Vec3> lowers,
                uniform ArrayView<Vec3> uppers,
                uniform ArrayView<int, 2> visits,
                uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= visits.shape[0])
        return;

    BvhQuery<BvhAabb> query = BvhQueryAabb(bvh, lowers[row], uppers[row]);
    int item;
    for (int visit = 0; BvhQueryNext(query, item, bvh_infinity); ++visit)
        visits[row, visit] = item + 1;
}

[shader("compute")]
[numthreads(16, 1, 1)]
void QueryAabbCandidates(uniform uint64_t bvh,
                         uniform ArrayView<Vec3> lowers,
                         uniform ArrayView<Vec3> uppers,
                         uniform ArrayView<int, 2> candidates,
                         uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= candidates.shape[0])
        return;

    BvhQuery<BvhAabb> query = BvhQueryAabb(bvh, lowers[row], uppers[row]);
    int item;
    while (query.FindNextCandidate(item, bvh_infinity))
        candidates[row, item] = candidates[row, item] + 1;
}

[shader("compute")]
[numthreads(16, 1, 1)]
void QuerySpheres(uniform uint64_t bvh,
                  uniform ArrayView<Vec3> centers,
                  uniform float radius,
                  uniform ArrayView<int, 2> hits,
                  uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= hits.shape[0])
        return;
    CountHits(BvhQuerySphere(bvh, centers[row], radius), bvh_infinity, hits, row);
}

[shader("compute")]
[numthreads(16, 1, 1)]
void QueryRays(uniform uint64_t bvh,
               uniform ArrayView<Vec3> starts,
               uniform ArrayView<Vec3> directions,
               uniform float max_dist,
               uniform ArrayView<int, 2> hits,
               uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= hits.shape[0])
        return;
    CountHits(BvhQueryRay(bvh, starts[row], directions[row]), max_dist, hits, row);
}

[shader("compute")]
[numthreads(16, 1, 1)]
void QueryCapsules(uniform uint64_t bvh,
                   uniform ArrayView<Vec3> starts,
                   uniform ArrayView<Vec3> directions,
                   uniform float radius,
                   uniform float max_dist,
                   uniform ArrayView<int, 2> hits,
                   uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= hits.shape[0])
        return;
    CountHits(BvhQueryCapsule(bvh, starts[row], directions[row], radius), max_dist, hits, row);
}

[shader("compute")]
[numthreads(16, 1, 1)]
void FindNearestBoxes(uniform uint64_t bvh,
                      uniform ArrayView<Vec3> starts,
                      uniform ArrayView<Vec3> directions,
                      uniform ArrayView<int> nearest,
                      uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= nearest.shape[0])
        return;

    BvhData data = *Ptr<BvhData>(bvh);
    BvhRay ray = BvhRay(starts[row], directions[row]);
    BvhStack stack;
    BvhRayCursor cursor = BvhRayCursor(data, ray, -1);
    float reach = bvh_infinity;
    int found = -1;
    bool has_node = data.item_count > 0;
    while (has_node)
    {
        BvhNode node = data.LoadNode(cursor.node);
        if (!node.IsLeaf())
        {
            has_node = cursor.Descend(node, reach, stack);
            continue;
        }

        for (int position = node.GetFirstItem(); position < node.GetEndItem(); ++position)
        {
            int item = data.primitives[position];
            float entry;
            bool is_nearer = ray.Intersects(data.lowers[item], data.uppers[item], entry) && entry < reach;
            if (!is_nearer)
                continue;

            reach = entry;
            found = item;
        }
        has_node = cursor.Pop(stack);
    }
    nearest[row] = found;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadRootBounds(uniform uint64_t bvh, uniform ArrayView<Vec3> bounds)
{
    BvhData data = *Ptr<BvhData>(bvh);
    bounds[0] = data.nodes[data.root].lower;
    bounds[1] = data.nodes[data.root].upper;
}

[shader("compute")]
[numthreads(16, 1, 1)]
void LookUpGroupRoots(uniform uint64_t bvh, uniform ArrayView<int> roots, uint3 thread: SV_DispatchThreadID)
{
    int group = int(thread.x);
    if (group < Length(roots))
        roots[group] = BvhGetGroupRoot(bvh, group);
}
