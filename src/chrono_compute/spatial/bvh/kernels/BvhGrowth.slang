// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/Bvh.slang"
#include "chrono_compute/spatial/bvh/kernels/BvhClimb.slang"

float MeasureNodeArea(BvhNode node)
{
    Vec3 size = max(node.upper - node.lower, 0.0);
    float area = 2.0 * (size.x * size.y + size.y * size.z + size.z * size.x);
    return isfinite(area) ? area : 0.0;
}

struct AreaClimber : BvhClimber {
    BvhData bvh;
    Ptr<float> area_sums;

    void WriteLeaf(int leaf)
    {
        StoreCoherently<float, 1>(area_sums + leaf, 0.0);
    }

    void WriteInner(int node)
    {
        BvhNode inner = bvh.nodes[node];
        float left = LoadCoherently<float, 1>(area_sums + inner.GetLeft());
        float right = LoadCoherently<float, 1>(area_sums + inner.GetRight());
        StoreCoherently<float, 1>(area_sums + node, MeasureNodeArea(inner) + (left + right));
    }
}

struct GroupAreas {
    float sum;
    float root;

    __init(Vec2 areas)
    {
        sum = areas.x;
        root = areas.y;
    }

    __init(BvhData bvh, ArrayView<float> area_sums, int node)
    {
        bool is_empty = node < 0;
        sum = is_empty ? 0.0 : area_sums[node];
        root = is_empty ? 0.0 : MeasureNodeArea(bvh.nodes[node]);
    }

    float GetSumOverRoot()
    {
        return root > 0.0 ? sum / root : 0.0;
    }
}

float DivideByBuilt(float now, float built)
{
    if (now == built)
        return 1.0;
    return built > 0.0 ? now / built : bvh_infinity;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ListGroupRoots(uniform uint64_t bvh,
                    uniform ArrayView<int> group_roots,
                    uint3 thread: SV_DispatchThreadID)
{
    int group = int(thread.x);
    if (group < Length(group_roots))
        group_roots[group] = BvhGetGroupRoot(bvh, group);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SumNodeAreas(uniform BvhData bvh,
                  uniform ArrayView<float> area_sums,
                  uint3 thread: SV_DispatchThreadID)
{
    int leaf = int(thread.x);
    if (leaf >= bvh.item_count)
        return;

    AreaClimber climber = {bvh, area_sums.data};
    ClimbFromLeaf(bvh, leaf, climber);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreBuiltAreas(uniform BvhData bvh,
                     uniform ArrayView<int> group_roots,
                     uniform ArrayView<float> area_sums,
                     uniform ArrayView<Vec2> built_areas,
                     uint3 thread: SV_DispatchThreadID)
{
    int group = int(thread.x);
    if (group >= Length(group_roots))
        return;

    GroupAreas areas = GroupAreas(bvh, area_sums, group_roots[group]);
    built_areas[group] = Vec2(areas.sum, areas.root);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreChosenBuiltAreas(uniform BvhData bvh,
                           uniform ArrayView<Bool> mask,
                           uniform ArrayView<int> group_roots,
                           uniform ArrayView<float> area_sums,
                           uniform ArrayView<Vec2> built_areas,
                           uint3 thread: SV_DispatchThreadID)
{
    int group = int(thread.x);
    if (group >= Length(mask) || !bool(mask[group]))
        return;

    GroupAreas areas = GroupAreas(bvh, area_sums, group_roots[group]);
    built_areas[group] = Vec2(areas.sum, areas.root);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CompareWithBuiltAreas(uniform BvhData bvh,
                           uniform ArrayView<int> group_roots,
                           uniform ArrayView<float> area_sums,
                           uniform ArrayView<Vec2> built_areas,
                           uniform ArrayView<float> growth,
                           uint3 thread: SV_DispatchThreadID)
{
    int group = int(thread.x);
    if (group >= Length(group_roots))
        return;

    GroupAreas now = GroupAreas(bvh, area_sums, group_roots[group]);
    GroupAreas built = GroupAreas(built_areas[group]);
    growth[group] = max(DivideByBuilt(now.sum, built.sum),
                        DivideByBuilt(now.GetSumOverRoot(), built.GetSumOverRoot()));
}
