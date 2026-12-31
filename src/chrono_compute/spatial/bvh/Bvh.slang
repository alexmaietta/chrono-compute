// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/bvh/BvhData.h"

namespace chrono_compute {

static const float bvh_infinity = asfloat(0x7f800000);

interface BvhVolume {
    bool Overlaps(Vec3 lower, Vec3 upper, float max_dist);
}

struct BvhAabb : BvhVolume {
    Vec3 lower;
    Vec3 upper;

    bool Overlaps(Vec3 lower, Vec3 upper, float max_dist)
    {
        return all(this.lower <= upper) && all(this.upper >= lower);
    }
}

struct BvhSphere : BvhVolume {
    Vec3 center;
    float radius;

    bool Overlaps(Vec3 lower, Vec3 upper, float max_dist)
    {
        Vec3 offset = center - clamp(center, lower, upper);
        return dot(offset, offset) <= radius * radius;
    }
}

struct BvhRay : BvhVolume {
    Vec3 start;
    Vec3 inverse_direction;

    __init(Vec3 start, Vec3 direction)
    {
        static const float parallel_slope = 1.0e-20;
        Vec3 slopes = select(direction == 0.0, Vec3(parallel_slope), direction);
        this.start = start;
        this.inverse_direction = 1.0 / slopes;
    }

    bool Intersects(Vec3 lower, Vec3 upper, out float entry)
    {
        static const float slab_rounding = 1.0000004;
        Vec3 to_lower = (lower - start) * inverse_direction;
        Vec3 to_upper = (upper - start) * inverse_direction;
        Vec3 near = min(to_lower, to_upper);
        Vec3 far = max(to_lower, to_upper);

        entry = max(near.x, max(near.y, near.z));
        float exit = min(far.x, min(far.y, far.z));
        return exit >= 0.0 && entry <= exit * slab_rounding;
    }

    bool Overlaps(Vec3 lower, Vec3 upper, float max_dist)
    {
        float entry;
        return Intersects(lower, upper, entry) && entry < max_dist;
    }
}

struct BvhCapsule : BvhVolume {
    BvhRay axis;
    float radius;

    bool Overlaps(Vec3 lower, Vec3 upper, float max_dist)
    {
        float entry;
        return axis.Intersects(lower - radius, upper + radius, entry) && entry <= max_dist;
    }
}

typealias BvhStack = int[bvh_stack_size];

struct BvhRayCursor {
    BvhData bvh;
    BvhRay bounds;
    int stack_count;
    int node;

    __init(BvhData bvh, BvhRay bounds, int root)
    {
        this.bvh = bvh;
        this.bounds = bounds;
        this.node = root < 0 ? bvh.root : root;
        this.stack_count = 0;
    }

    [mutating] void Push(int node, inout BvhStack stack)
    {
        stack[stack_count++] = node;
    }

    [mutating] bool Pop(inout BvhStack stack)
    {
        if (stack_count == 0)
            return false;

        node = stack[--stack_count];
        return true;
    }

    [mutating] bool Descend(BvhNode inner, float reach, inout BvhStack stack)
    {
        float left_entry;
        float right_entry;
        bool enters_left = Enters(inner.GetLeft(), reach, left_entry);
        bool enters_right = Enters(inner.GetRight(), reach, right_entry);

        if (enters_left && enters_right)
        {
            bool is_left_nearer = left_entry < right_entry;
            Push(is_left_nearer ? inner.GetRight() : inner.GetLeft(), stack);
            node = is_left_nearer ? inner.GetLeft() : inner.GetRight();
            return true;
        }

        if (enters_left || enters_right)
        {
            node = enters_left ? inner.GetLeft() : inner.GetRight();
            return true;
        }

        return Pop(stack);
    }

    bool Enters(int child, float reach, out float entry)
    {
        BvhNode box = bvh.LoadNode(child);
        return bounds.Intersects(box.lower, box.upper, entry) && entry < reach;
    }
}

struct BvhQuery<Volume : BvhVolume> {
    BvhData bvh;
    Volume volume;
    BvhStack stack;
    int stack_count;
    int next_item;
    int end_item;

    __init(uint64_t id, Volume volume, int root)
    {
        this.bvh = *Ptr<BvhData>(id);
        this.volume = volume;
        this.stack[0] = root < 0 ? this.bvh.root : root;
        this.stack_count = this.bvh.item_count > 0 ? 1 : 0;
        this.next_item = 0;
        this.end_item = 0;
    }

    [mutating] bool FindNext(out int index, float max_dist)
    {
        while (FindNextCandidate(index, max_dist))
        {
            if (!bvh.HasItemBounds() ||
                volume.Overlaps(bvh.lowers[index], bvh.uppers[index], max_dist))
                return true;
        }
        return false;
    }

    [mutating] bool FindNextCandidate(out int index, float max_dist)
    {
        BvhData tree = bvh;
        Volume bounds = volume;
        int count = stack_count;
        int item = next_item;
        int end = end_item;

        while (item == end && count > 0)
        {
            BvhNode node = tree.LoadNode(stack[--count]);
            if (!bounds.Overlaps(node.lower, node.upper, max_dist))
                continue;

            if (node.IsLeaf())
            {
                item = node.GetFirstItem();
                end = node.GetEndItem();
                continue;
            }

            stack[count++] = node.GetLeft();
            stack[count++] = node.GetRight();
        }

        bool is_found = item != end;
        index = is_found ? tree.primitives[item++] : -1;
        stack_count = count;
        next_item = item;
        end_item = end;
        return is_found;
    }
}

BvhQuery<BvhAabb> BvhQueryAabb(uint64_t id, Vec3 low, Vec3 high, int root = -1)
{
    BvhAabb box = {low, high};
    return BvhQuery<BvhAabb>(id, box, root);
}

BvhQuery<BvhSphere> BvhQuerySphere(uint64_t id, Vec3 center, float radius, int root = -1)
{
    BvhSphere sphere = {center, max(radius, 0.0)};
    return BvhQuery<BvhSphere>(id, sphere, root);
}

BvhQuery<BvhRay> BvhQueryRay(uint64_t id, Vec3 start, Vec3 dir, int root = -1)
{
    return BvhQuery<BvhRay>(id, BvhRay(start, dir), root);
}

BvhQuery<BvhCapsule>
BvhQueryCapsule(uint64_t id, Vec3 start, Vec3 dir, float radius, int root = -1)
{
    BvhCapsule capsule = {BvhRay(start, dir), max(radius, 0.0)};
    return BvhQuery<BvhCapsule>(id, capsule, root);
}

bool BvhQueryNext<Volume : BvhVolume>(inout BvhQuery<Volume> query,
                                      out int index,
                                      float max_dist = bvh_infinity)
{
    return query.FindNext(index, max_dist);
}

int CountItemsBeforeGroup(BvhData bvh, int64_t group)
{
    int first = 0;
    int length = bvh.item_count;
    while (length > 1)
    {
        int half = length / 2;
        bool is_middle_before = int64_t(bvh.groups[bvh.primitives[first + half]]) < group;
        if (is_middle_before)
            first += half;
        length -= half;
    }

    bool is_first_before = int64_t(bvh.groups[bvh.primitives[first]]) < group;
    return is_first_before ? first + 1 : first;
}

int CountAncestors(BvhData bvh, int node)
{
    int count = 0;
    for (int parent = bvh.parents[node]; parent >= 0; parent = bvh.parents[parent])
        ++count;
    return count;
}

int FindCommonAncestor(BvhData bvh, int first, int second)
{
    int first_depth = CountAncestors(bvh, first);
    int second_depth = CountAncestors(bvh, second);
    for (; first_depth > second_depth; --first_depth)
        first = bvh.parents[first];
    for (; second_depth > first_depth; --second_depth)
        second = bvh.parents[second];

    while (first != second)
    {
        first = bvh.parents[first];
        second = bvh.parents[second];
    }
    return first;
}

int BvhGetGroupRoot(uint64_t id, int group)
{
    BvhData bvh = *Ptr<BvhData>(id);
    if (bvh.item_count == 0)
        return -1;

    if (!bvh.HasGroups())
        return group == 0 ? bvh.root : -1;

    int first_leaf = CountItemsBeforeGroup(bvh, group);
    int end_leaf = CountItemsBeforeGroup(bvh, int64_t(group) + 1);
    if (first_leaf == end_leaf)
        return -1;
    return FindCommonAncestor(bvh, first_leaf, end_leaf - 1);
}

}  // namespace chrono_compute
